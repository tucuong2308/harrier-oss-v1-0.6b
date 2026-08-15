"""
advanced_rag.py

Rerank LangChain Document bằng Qwen3-Reranker-4B chạy trên vLLM.

Server tương ứng:
    http://127.0.0.1:8001/v1/rerank

Cài dependency:
    pip install httpx tenacity langchain-core

Ví dụ:
    rag = AsyncAdvancedRag(
        query=user_query,
        chunks=retrieved_chunks,
        top_k=8,
    )
    reranked_chunks = await rag.rerank()

Lưu ý:
- Không dùng ChatPromptTemplate.
- Không dùng LLM để generate JSON/order/is_relevant nữa.
- vLLM/Qwen3-Reranker chấm từng cặp query-document và trả relevance_score.
- `index` trong response là index của document đầu vào (0-based).
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

import httpx
from langchain_core.documents import Document
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)


# ============================================================================
# CONFIG
# ============================================================================

RERANKER_URL = os.getenv(
    "RERANKER_URL",
    "http://127.0.0.1:8001/v1/rerank",
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "qwen3-reranker-4b",
)

DEFAULT_TOP_K = int(
    os.getenv("RERANK_TOP_K", "8")
)

REQUEST_TIMEOUT = float(
    os.getenv("RERANK_TIMEOUT", "120")
)

# Để None lúc đầu.
# Sau khi benchmark score trên dữ liệu thật mới nên đặt threshold.
DEFAULT_MIN_SCORE: float | None = None


# ============================================================================
# LOGGING
# ============================================================================

logger = logging.getLogger(__name__)


# ============================================================================
# EXCEPTIONS
# ============================================================================

class RerankerError(RuntimeError):
    """Base exception cho reranker."""


class RerankerTemporaryError(RerankerError):
    """Lỗi tạm thời, có thể retry: 429/5xx."""


class RerankerResponseError(RerankerError):
    """Response không đúng format hoặc request sai."""


# ============================================================================
# RERANKER CLIENT
# ============================================================================

class Qwen3RerankerClient:
    """
    Async client gọi vLLM /v1/rerank.

    Request:
        {
            "model": "qwen3-reranker-4b",
            "query": "...",
            "documents": ["...", "..."],
            "top_n": 8
        }

    Response mong đợi:
        {
            "results": [
                {
                    "index": 2,
                    "relevance_score": 0.98
                },
                ...
            ]
        }
    """

    def __init__(
        self,
        url: str = RERANKER_URL,
        model: str = RERANKER_MODEL,
        timeout: float = REQUEST_TIMEOUT,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout

    @retry(
        wait=wait_exponential(
            multiplier=1,
            min=1,
            max=10,
        ),
        stop=stop_after_attempt(3),
        retry=retry_if_exception_type(
            (
                httpx.TimeoutException,
                httpx.TransportError,
                RerankerTemporaryError,
            )
        ),
        reraise=True,
    )
    async def rerank(
        self,
        query: str,
        documents: list[str],
        top_n: int | None = None,
    ) -> list[dict[str, Any]]:
        if not query.strip():
            raise ValueError("query không được rỗng")

        if not documents:
            return []

        if top_n is None:
            top_n = len(documents)

        top_n = max(
            1,
            min(top_n, len(documents)),
        )

        payload = {
            "model": self.model,
            "query": query,
            "documents": documents,
            "top_n": top_n,
        }

        timeout = httpx.Timeout(
            timeout=self.timeout,
            connect=min(10.0, self.timeout),
        )

        try:
            async with httpx.AsyncClient(
                timeout=timeout,
            ) as client:
                response = await client.post(
                    self.url,
                    json=payload,
                    headers={
                        "Accept": "application/json",
                        "Content-Type": "application/json",
                    },
                )
        except (
            httpx.TimeoutException,
            httpx.TransportError,
        ):
            # Tenacity sẽ retry.
            raise

        # 429 hoặc server lỗi: retry.
        if (
            response.status_code == 429
            or response.status_code >= 500
        ):
            raise RerankerTemporaryError(
                "Reranker temporary error: "
                f"HTTP {response.status_code} - "
                f"{response.text[:1000]}"
            )

        # 4xx thường là URL/model/payload sai.
        if response.status_code >= 400:
            raise RerankerResponseError(
                "Reranker request failed: "
                f"HTTP {response.status_code} - "
                f"{response.text[:2000]}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise RerankerResponseError(
                "Reranker trả response không phải JSON."
            ) from exc

        results = data.get("results")

        if not isinstance(results, list):
            raise RerankerResponseError(
                "Response không có `results` dạng list. "
                f"Response: {data}"
            )

        return self._validate_results(
            results=results,
            num_documents=len(documents),
        )

    @staticmethod
    def _validate_results(
        results: list[Any],
        num_documents: int,
    ) -> list[dict[str, Any]]:
        """
        Kiểm tra index/score để tránh map nhầm chunk.
        """
        validated: list[dict[str, Any]] = []
        seen_indexes: set[int] = set()

        for pos, item in enumerate(results):
            if not isinstance(item, dict):
                raise RerankerResponseError(
                    f"results[{pos}] không phải object: {item!r}"
                )

            if "index" not in item:
                raise RerankerResponseError(
                    f"results[{pos}] thiếu `index`: {item!r}"
                )

            if "relevance_score" not in item:
                raise RerankerResponseError(
                    f"results[{pos}] thiếu `relevance_score`: {item!r}"
                )

            try:
                index = int(item["index"])
                score = float(item["relevance_score"])
            except (TypeError, ValueError) as exc:
                raise RerankerResponseError(
                    f"results[{pos}] có index/score không hợp lệ: {item!r}"
                ) from exc

            if index < 0 or index >= num_documents:
                raise RerankerResponseError(
                    f"Reranker trả index={index}, "
                    f"nhưng chỉ có {num_documents} documents."
                )

            if index in seen_indexes:
                raise RerankerResponseError(
                    f"Reranker trả duplicate index={index}."
                )

            seen_indexes.add(index)

            validated.append(
                {
                    "index": index,
                    "relevance_score": score,
                }
            )

        # /rerank đáng lẽ đã sort.
        # Sort lại để client vẫn an toàn nếu backend thay đổi.
        validated.sort(
            key=lambda x: x["relevance_score"],
            reverse=True,
        )

        return validated


# ============================================================================
# ADVANCED RAG
# ============================================================================

class AsyncAdvancedRag:
    """
    Thay thế logic rerank cũ dùng LLM structured output.

    Giữ `llm` trong __init__ để tương thích với code hiện tại của bạn.
    Method rerank() không dùng `llm`.

    Input:
        query: câu hỏi user
        chunks: list[Document] lấy từ vector search
        llm: optional, để các method khác của class vẫn có thể dùng

    Output:
        list[Document] đã:
        - sort theo relevance_score giảm dần
        - giới hạn top_k
        - optional filter min_score
        - thêm metadata rerank
    """

    def __init__(
        self,
        query: str,
        chunks: list[Document],
        llm: Any | None = None,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float | None = DEFAULT_MIN_SCORE,
        reranker_url: str = RERANKER_URL,
        reranker_model: str = RERANKER_MODEL,
    ) -> None:
        self.query = query.strip()
        self.chunks = chunks
        self.llm = llm

        if not self.query:
            raise ValueError("query không được rỗng")

        if top_k <= 0:
            raise ValueError("top_k phải > 0")

        self.top_k = top_k
        self.min_score = min_score

        self.reranker_client = Qwen3RerankerClient(
            url=reranker_url,
            model=reranker_model,
        )

    async def rerank(self) -> list[Document]:
        """
        Rerank chunks bằng Qwen3-Reranker-4B.

        Không:
        - generate JSON
        - generate `order`
        - generate `is_relevant`
        - parse structured output

        Qwen3-Reranker trả relevance_score trực tiếp.
        """

        if not self.chunks:
            logger.debug(
                "Không có chunk -> bỏ qua rerank."
            )
            return []

        # --------------------------------------------------------------------
        # 1. Loại chunk rỗng nhưng vẫn giữ original index.
        # --------------------------------------------------------------------

        valid_chunks: list[
            tuple[int, Document]
        ] = []

        for original_index, chunk in enumerate(
            self.chunks
        ):
            text = chunk.page_content

            if (
                not text
                or not text.strip()
            ):
                continue

            valid_chunks.append(
                (original_index, chunk)
            )

        if not valid_chunks:
            logger.debug(
                "Tất cả chunks đều rỗng."
            )
            return []

        # --------------------------------------------------------------------
        # 2. Chuyển LangChain Documents -> list[str].
        # --------------------------------------------------------------------

        documents = [
            chunk.page_content
            for _, chunk in valid_chunks
        ]

        top_n = min(
            self.top_k,
            len(documents),
        )

        logger.info(
            "Rerank %d chunks -> top %d | model=%s",
            len(documents),
            top_n,
            self.reranker_client.model,
        )

        # --------------------------------------------------------------------
        # 3. Gọi vLLM.
        # --------------------------------------------------------------------

        results = await self.reranker_client.rerank(
            query=self.query,
            documents=documents,
            top_n=top_n,
        )

        # --------------------------------------------------------------------
        # 4. Map `index` của vLLM về Document gốc.
        # --------------------------------------------------------------------

        reranked_chunks: list[Document] = []

        for rank, result in enumerate(
            results,
            start=1,
        ):
            compact_index = result["index"]
            score = result["relevance_score"]

            # Optional threshold.
            if (
                self.min_score is not None
                and score < self.min_score
            ):
                continue

            (
                original_index,
                original_chunk,
            ) = valid_chunks[compact_index]

            # Copy metadata, không mutate Document gốc.
            metadata = dict(
                original_chunk.metadata or {}
            )

            metadata.update(
                {
                    # Score trực tiếp từ reranker.
                    "rerank_score": score,

                    # Rank 1 = relevant nhất.
                    "rerank_rank": rank,

                    # Index thật trong self.chunks, 0-based.
                    "rerank_original_index": original_index,

                    # ID 1-based cho dễ debug giống code cũ.
                    "rerank_original_chunk_id": (
                        original_index + 1
                    ),
                }
            )

            reranked_chunks.append(
                Document(
                    page_content=(
                        original_chunk.page_content
                    ),
                    metadata=metadata,
                )
            )

        logger.info(
            "Rerank xong: %d -> %d chunks.",
            len(self.chunks),
            len(reranked_chunks),
        )

        return reranked_chunks


# ============================================================================
# OPTIONAL HELPER
# ============================================================================

async def rerank_documents(
    query: str,
    chunks: list[Document],
    *,
    top_k: int = DEFAULT_TOP_K,
    min_score: float | None = DEFAULT_MIN_SCORE,
) -> list[Document]:
    """
    Helper nếu bạn không muốn tạo object AsyncAdvancedRag.

    Ví dụ:
        chunks = await rerank_documents(
            query,
            chunks,
            top_k=8,
        )
    """
    rag = AsyncAdvancedRag(
        query=query,
        chunks=chunks,
        top_k=top_k,
        min_score=min_score,
    )

    return await rag.rerank()


# ============================================================================
# TEST
# ============================================================================

async def _test() -> None:
    """
    Test độc lập:

        python advanced_rag.py

    Yêu cầu reranker server đang chạy:
        http://127.0.0.1:8001/v1/rerank
    """

    logging.basicConfig(
        level=logging.INFO,
        format=(
            "%(asctime)s | "
            "%(levelname)s | "
            "%(name)s | "
            "%(message)s"
        ),
    )

    query = (
        "RTX 5880 có bao nhiêu VRAM?"
    )

    chunks = [
        Document(
            page_content=(
                "RTX 4090 có 24GB VRAM."
            ),
            metadata={
                "source": "doc_1",
            },
        ),
        Document(
            page_content=(
                "NVIDIA RTX 5880 Ada có "
                "48GB GDDR6 ECC."
            ),
            metadata={
                "source": "doc_2",
            },
        ),
        Document(
            page_content=(
                "Hôm nay thời tiết đẹp."
            ),
            metadata={
                "source": "doc_3",
            },
        ),
        Document(
            page_content=(
                "RTX workstation thường có "
                "dung lượng VRAM lớn."
            ),
            metadata={
                "source": "doc_4",
            },
        ),
    ]

    reranked = await rerank_documents(
        query=query,
        chunks=chunks,
        top_k=4,
    )

    print("\n===== RERANK RESULT =====")

    for doc in reranked:
        print(
            "rank={rank} | "
            "score={score:.6f} | "
            "original_id={original_id} | "
            "text={text}".format(
                rank=doc.metadata[
                    "rerank_rank"
                ],
                score=doc.metadata[
                    "rerank_score"
                ],
                original_id=doc.metadata[
                    "rerank_original_chunk_id"
                ],
                text=doc.page_content,
            )
        )


if __name__ == "__main__":
    asyncio.run(_test())
