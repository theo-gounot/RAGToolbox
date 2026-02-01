import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Query, status

from ragtoolbox.server.app import get_job_manager
from ragtoolbox.server.schemas import JobListResponse, JobResponse, JobStatus

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("", response_model=JobListResponse)
async def list_jobs(
    collection: Optional[str] = Query(None, description="Filter by collection name"),
    job_status: Optional[JobStatus] = Query(None, alias="status", description="Filter by job status"),
) -> JobListResponse:
    """List all jobs with optional filters."""
    job_manager = get_job_manager()
    jobs = await job_manager.list_jobs(collection=collection, status=job_status)
    return JobListResponse(jobs=[job.to_response() for job in jobs])


@router.get("/{job_id}", response_model=JobResponse)
async def get_job(job_id: str) -> JobResponse:
    """Get the status of a specific job."""
    job_manager = get_job_manager()
    job = await job_manager.get_job(job_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found",
        )

    return job.to_response()


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def cancel_or_delete_job(job_id: str) -> None:
    """
    Cancel a running job or delete a completed/failed job.

    - If job is pending or processing: cancels it
    - If job is completed, failed, or cancelled: deletes it from history
    """
    job_manager = get_job_manager()
    job = await job_manager.get_job(job_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Job '{job_id}' not found",
        )

    # Try to cancel if still running
    if job.status in (JobStatus.PENDING, JobStatus.PROCESSING):
        cancelled = await job_manager.cancel_job(job_id)
        if not cancelled:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to cancel job",
            )
        return

    # Delete completed job
    deleted = await job_manager.delete_job(job_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete job",
        )
