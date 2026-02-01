import asyncio
import logging
import uuid
from datetime import datetime
from typing import Any, Callable, Coroutine, Dict, List, Optional

from ragtoolbox.server.schemas import JobResponse, JobStatus

logger = logging.getLogger(__name__)


class Job:
    """Represents an async job."""

    def __init__(
        self,
        job_id: str,
        collection: str,
        task: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
        **kwargs: Any,
    ):
        self.job_id = job_id
        self.collection = collection
        self.task = task
        self.kwargs = kwargs
        self.status = JobStatus.PENDING
        self.created_at = datetime.utcnow()
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        self.progress = 0
        self.message: Optional[str] = None
        self.error: Optional[str] = None
        self.result: Optional[Dict[str, Any]] = None
        self._task: Optional[asyncio.Task] = None
        self._cancelled = False

    def to_response(self) -> JobResponse:
        """Convert to API response."""
        return JobResponse(
            job_id=self.job_id,
            status=self.status,
            collection=self.collection,
            created_at=self.created_at,
            started_at=self.started_at,
            completed_at=self.completed_at,
            progress=self.progress,
            message=self.message,
            error=self.error,
            result=self.result,
        )

    def update_progress(self, progress: int, message: Optional[str] = None) -> None:
        """Update job progress."""
        self.progress = min(max(progress, 0), 100)
        if message:
            self.message = message


class JobManager:
    """In-memory job queue manager."""

    def __init__(self) -> None:
        self._jobs: Dict[str, Job] = {}
        self._lock = asyncio.Lock()

    async def create_job(
        self,
        collection: str,
        task: Callable[..., Coroutine[Any, Any, Dict[str, Any]]],
        **kwargs: Any,
    ) -> Job:
        """Create and start a new job."""
        job_id = str(uuid.uuid4())
        job = Job(job_id, collection, task, **kwargs)

        async with self._lock:
            self._jobs[job_id] = job

        # Start the job in the background
        job._task = asyncio.create_task(self._run_job(job))

        return job

    async def _run_job(self, job: Job) -> None:
        """Execute a job."""
        try:
            job.status = JobStatus.PROCESSING
            job.started_at = datetime.utcnow()
            job.message = "Processing started"

            # Execute the task with progress callback
            result = await job.task(
                job=job,
                **job.kwargs,
            )

            if job._cancelled:
                return

            job.status = JobStatus.COMPLETED
            job.completed_at = datetime.utcnow()
            job.progress = 100
            job.result = result
            job.message = "Processing completed"
            logger.info(f"Job {job.job_id} completed successfully")

        except asyncio.CancelledError:
            job.status = JobStatus.CANCELLED
            job.completed_at = datetime.utcnow()
            job.message = "Job was cancelled"
            logger.info(f"Job {job.job_id} was cancelled")

        except Exception as e:
            job.status = JobStatus.FAILED
            job.completed_at = datetime.utcnow()
            job.error = str(e)
            job.message = f"Processing failed: {e}"
            logger.error(f"Job {job.job_id} failed: {e}")

    async def get_job(self, job_id: str) -> Optional[Job]:
        """Get a job by ID."""
        async with self._lock:
            return self._jobs.get(job_id)

    async def list_jobs(
        self,
        collection: Optional[str] = None,
        status: Optional[JobStatus] = None,
    ) -> List[Job]:
        """List jobs with optional filters."""
        async with self._lock:
            jobs = list(self._jobs.values())

        if collection:
            jobs = [j for j in jobs if j.collection == collection]
        if status:
            jobs = [j for j in jobs if j.status == status]

        # Sort by created_at descending
        jobs.sort(key=lambda j: j.created_at, reverse=True)
        return jobs

    async def cancel_job(self, job_id: str) -> bool:
        """Cancel a running job."""
        async with self._lock:
            job = self._jobs.get(job_id)

        if not job:
            return False

        if job.status not in (JobStatus.PENDING, JobStatus.PROCESSING):
            return False

        job._cancelled = True
        if job._task and not job._task.done():
            job._task.cancel()

        job.status = JobStatus.CANCELLED
        job.completed_at = datetime.utcnow()
        job.message = "Job was cancelled by user"
        return True

    async def delete_job(self, job_id: str) -> bool:
        """Delete a completed/failed job from history."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return False

            # Only allow deleting finished jobs
            if job.status in (JobStatus.PENDING, JobStatus.PROCESSING):
                return False

            del self._jobs[job_id]
            return True

    async def shutdown(self) -> None:
        """Cancel all running jobs on shutdown."""
        async with self._lock:
            for job in self._jobs.values():
                if job._task and not job._task.done():
                    job._task.cancel()

        # Wait for all tasks to complete
        tasks = [j._task for j in self._jobs.values() if j._task]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
