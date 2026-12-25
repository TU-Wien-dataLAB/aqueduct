import logging
import os
from datetime import timedelta

from celery import Celery
from django.conf import settings
from django.utils import timezone

logger = logging.getLogger("aqueduct")

# Set the default Django settings module for the 'celery' program.
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "aqueduct.settings")

app = Celery("aqueduct")

# Using a string here means the worker doesn't have to serialize
# the configuration object to child processes.
# - namespace='CELERY' means all celery-related configuration keys
#   should have a `CELERY_` prefix.
app.config_from_object("django.conf:settings", namespace="CELERY")

# Load task modules from all registered Django apps.
app.autodiscover_tasks()


@app.task(bind=True, ignore_result=True)
def delete_old_requests(self: object) -> None:
    """
    Deletes Request objects older than REQUEST_RETENTION_DAYS.
    """
    from management.models import Request  # Import here to avoid issues at startup

    retention_days = getattr(settings, "REQUEST_RETENTION_DAYS", 30)
    cutoff = timezone.now() - timedelta(days=retention_days)
    old_requests = Request.objects.filter(timestamp__lt=cutoff)
    count = old_requests.count()
    old_requests.delete()
    logger.info("Deleted %s requests older than %s days (before %s)", count, retention_days, cutoff)


@app.task(bind=True, ignore_result=True)
def delete_silk_models(self: object) -> None:
    """
    Clears Silk's profiling logs.
    """
    import silk.models  # type: ignore[import-untyped]
    from silk.utils.data_deletion import delete_model  # type: ignore[import-untyped]

    delete_model(silk.models.Profile)
    delete_model(silk.models.SQLQuery)
    delete_model(silk.models.Response)
    delete_model(silk.models.Request)
    logger.info("Cleared Silk profiling logs.")


@app.task(bind=True, ignore_result=True)
def delete_expired_files_and_batches(self: object) -> None:
    """
    Deletes expired FileObject and Batch records.

    Attempts to delete all expired files from the upstream provider in a single
    event loop before deleting their local database records. Files already absent
    upstream (404) count as deleted; files whose upstream deletion fails are kept
    locally so subsequent cleanup runs can retry.
    """
    from management.models import Batch, FileObject
    from management.upstream_delete import delete_objects_upstream, format_failed_upstream_ids

    now_ts = int(timezone.now().timestamp())

    # Expired files
    files_list = list(FileObject.objects.filter(expires_at__isnull=False, expires_at__lt=now_ts))
    result = delete_objects_upstream(files_list)
    if not result.files_api_configured:
        logger.warning("Files API not configured - will skip upstream deletion")

    deleted_files = 0
    if result.deletable_ids:
        _, deleted_by_model = FileObject.objects.filter(pk__in=result.deletable_ids).delete()
        deleted_files = deleted_by_model.get(FileObject._meta.label, 0)

    if result.failed_ids:
        logger.warning(
            "Kept %s expired file(s) locally after upstream deletion failed: %s",
            len(result.failed_ids),
            format_failed_upstream_ids(result.failed_ids),
        )

    logger.info(
        "Deleted %s expired files (%s from upstream).", deleted_files, result.upstream_deleted
    )

    # Expired batches - just delete local records
    # (batch resources are managed by the upstream provider)
    batches_qs = Batch.objects.filter(expires_at__isnull=False, expires_at__lt=now_ts)
    batches_count, _ = batches_qs.delete()
    logger.info("Deleted %s expired batches.", batches_count)
