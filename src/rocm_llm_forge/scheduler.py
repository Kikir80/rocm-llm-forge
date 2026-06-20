"""
Continuous batching scheduler for maximum GPU utilization.
"""

import time
import threading
from dataclasses import dataclass, field
from typing import List, Optional, Dict
from collections import deque
import logging

logger = logging.getLogger(__name__)


@dataclass
class BatchItem:
    """A single item in the batch queue."""
    request_id: str
    prompt_tokens: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    created_at: float = field(default_factory=time.time)
    priority: int = 0


class ContinuousBatchScheduler:
    """
    Dynamic batching scheduler that maximizes GPU utilization.
    
    Features:
        - Continuous batching (new requests join running batch)
        - Priority-based scheduling
        - Preemption for long-running requests
        - Token budget management
    """

    def __init__(
        self,
        max_batch_size: int = 256,
        max_tokens: int = 8192,
        priority_scheduling: bool = True,
    ):
        self.max_batch_size = max_batch_size
        self.max_tokens = max_tokens
        self.priority_scheduling = priority_scheduling
        
        self._queue: deque[BatchItem] = deque()
        self._active_batch: List[BatchItem] = []
        self._lock = threading.Lock()
        self._request_counter = 0
        
        logger.info(
            f"Scheduler initialized: max_batch={max_batch_size}, "
            f"max_tokens={max_tokens}"
        )

    def add_request(
        self,
        prompt_tokens: List[int],
        max_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 1.0,
        priority: int = 0,
    ) -> str:
        """Add a new request to the queue. Returns request ID."""
        with self._lock:
            self._request_counter += 1
            request_id = f"req-{self._request_counter}"
            
            item = BatchItem(
                request_id=request_id,
                prompt_tokens=prompt_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                priority=priority,
            )
            
            self._queue.append(item)
            logger.debug(f"Request {request_id} added to queue (queue size: {len(self._queue)})")
            
            return request_id

    def get_next_batch(self) -> List[BatchItem]:
        """
        Get the next batch of requests to process.
        
        Fills the batch up to max_batch_size and max_tokens limits,
        prioritizing by priority and arrival time.
        """
        with self._lock:
            batch = []
            total_tokens = 0
            
            # Sort queue by priority if enabled
            if self.priority_scheduling:
                sorted_queue = sorted(
                    self._queue,
                    key=lambda x: (-x.priority, x.created_at),
                )
            else:
                sorted_queue = list(self._queue)
            
            remaining = deque()
            for item in sorted_queue:
                estimated_tokens = len(item.prompt_tokens) + item.max_tokens
                
                if (
                    len(batch) < self.max_batch_size
                    and total_tokens + estimated_tokens <= self.max_tokens
                ):
                    batch.append(item)
                    total_tokens += estimated_tokens
                else:
                    remaining.append(item)
            
            self._queue = remaining
            self._active_batch = batch
            
            if batch:
                logger.info(
                    f"Batch formed: {len(batch)} requests, "
                    f"{total_tokens} estimated tokens"
                )
            
            return batch

    def preempt(self, item: BatchItem) -> None:
        """Preempt a running request and put it back in the queue."""
        with self._lock:
            if item in self._active_batch:
                self._active_batch.remove(item)
                item.priority -= 1  # Lower priority after preemption
                self._queue.appendleft(item)
                logger.debug(f"Request {item.request_id} preempted")

    @property
    def queue_size(self) -> int:
        return len(self._queue)

    @property
    def active_batch_size(self) -> int:
        return len(self._active_batch)

    def get_stats(self) -> Dict:
        """Get scheduler statistics."""
        return {
            "queue_size": self.queue_size,
            "active_batch_size": self.active_batch_size,
            "total_requests": self._request_counter,
            "max_batch_size": self.max_batch_size,
            "max_tokens": self.max_tokens,
        }
