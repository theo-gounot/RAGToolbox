import asyncio
from typing import Any, Dict

import pytest

from ragtoolbox.server.jobs import Job, JobManager
from ragtoolbox.server.schemas import JobStatus


async def simple_task(job: Job, value: int = 0) -> Dict[str, Any]:
    """Simple test task."""
    job.update_progress(50, "Working...")
    await asyncio.sleep(0.1)
    return {"result": value * 2}


async def failing_task(job: Job) -> Dict[str, Any]:
    """Task that always fails."""
    job.update_progress(10, "About to fail...")
    raise ValueError("Intentional failure")


async def slow_task(job: Job) -> Dict[str, Any]:
    """Task that takes a while."""
    for i in range(10):
        if job._cancelled:
            return {"cancelled": True}
        job.update_progress(i * 10, f"Step {i}")
        await asyncio.sleep(0.1)
    return {"completed": True}


@pytest.fixture
def job_manager():
    return JobManager()


@pytest.mark.asyncio
async def test_create_and_run_job(job_manager):
    """Test creating and running a simple job."""
    job = await job_manager.create_job(
        collection="test",
        task=simple_task,
        value=5,
    )

    assert job.job_id is not None
    assert job.collection == "test"
    assert job.status in (JobStatus.PENDING, JobStatus.PROCESSING)

    # Wait for completion
    await asyncio.sleep(0.3)

    assert job.status == JobStatus.COMPLETED
    assert job.progress == 100
    assert job.result == {"result": 10}


@pytest.mark.asyncio
async def test_job_failure(job_manager):
    """Test job failure handling."""
    job = await job_manager.create_job(
        collection="test",
        task=failing_task,
    )

    # Wait for failure
    await asyncio.sleep(0.3)

    assert job.status == JobStatus.FAILED
    assert "Intentional failure" in job.error


@pytest.mark.asyncio
async def test_get_job(job_manager):
    """Test getting a job by ID."""
    job = await job_manager.create_job(
        collection="test",
        task=simple_task,
    )

    retrieved = await job_manager.get_job(job.job_id)
    assert retrieved is not None
    assert retrieved.job_id == job.job_id


@pytest.mark.asyncio
async def test_get_nonexistent_job(job_manager):
    """Test getting a job that doesn't exist."""
    job = await job_manager.get_job("nonexistent")
    assert job is None


@pytest.mark.asyncio
async def test_list_jobs(job_manager):
    """Test listing jobs."""
    # Create multiple jobs
    await job_manager.create_job(collection="col1", task=simple_task)
    await job_manager.create_job(collection="col2", task=simple_task)

    # List all
    jobs = await job_manager.list_jobs()
    assert len(jobs) == 2

    # Filter by collection
    jobs = await job_manager.list_jobs(collection="col1")
    assert len(jobs) == 1
    assert jobs[0].collection == "col1"


@pytest.mark.asyncio
async def test_cancel_job(job_manager):
    """Test cancelling a running job."""
    job = await job_manager.create_job(
        collection="test",
        task=slow_task,
    )

    # Give it time to start
    await asyncio.sleep(0.1)

    # Cancel
    result = await job_manager.cancel_job(job.job_id)
    assert result is True
    assert job.status == JobStatus.CANCELLED


@pytest.mark.asyncio
async def test_cancel_completed_job(job_manager):
    """Test that we can't cancel a completed job."""
    job = await job_manager.create_job(
        collection="test",
        task=simple_task,
    )

    # Wait for completion
    await asyncio.sleep(0.3)
    assert job.status == JobStatus.COMPLETED

    # Try to cancel
    result = await job_manager.cancel_job(job.job_id)
    assert result is False


@pytest.mark.asyncio
async def test_delete_completed_job(job_manager):
    """Test deleting a completed job."""
    job = await job_manager.create_job(
        collection="test",
        task=simple_task,
    )

    # Wait for completion
    await asyncio.sleep(0.3)
    assert job.status == JobStatus.COMPLETED

    # Delete
    result = await job_manager.delete_job(job.job_id)
    assert result is True

    # Verify deletion
    retrieved = await job_manager.get_job(job.job_id)
    assert retrieved is None


@pytest.mark.asyncio
async def test_delete_running_job(job_manager):
    """Test that we can't delete a running job."""
    job = await job_manager.create_job(
        collection="test",
        task=slow_task,
    )

    # Give it time to start
    await asyncio.sleep(0.1)

    # Try to delete
    result = await job_manager.delete_job(job.job_id)
    assert result is False


@pytest.mark.asyncio
async def test_job_progress_update(job_manager):
    """Test job progress updates."""
    job = await job_manager.create_job(
        collection="test",
        task=simple_task,
    )

    # Job should update progress
    await asyncio.sleep(0.15)

    # Check that progress was tracked
    assert job.progress >= 0


@pytest.mark.asyncio
async def test_job_to_response(job_manager):
    """Test converting job to response format."""
    job = await job_manager.create_job(
        collection="test",
        task=simple_task,
    )

    response = job.to_response()
    assert response.job_id == job.job_id
    assert response.collection == "test"
    assert response.created_at is not None


@pytest.mark.asyncio
async def test_shutdown(job_manager):
    """Test graceful shutdown."""
    # Start some jobs
    await job_manager.create_job(collection="test", task=slow_task)
    await job_manager.create_job(collection="test", task=slow_task)

    # Give them time to start
    await asyncio.sleep(0.1)

    # Shutdown should cancel all running jobs
    await job_manager.shutdown()

    # Verify all jobs are no longer processing
    jobs = await job_manager.list_jobs()
    for job in jobs:
        assert job.status != JobStatus.PROCESSING
