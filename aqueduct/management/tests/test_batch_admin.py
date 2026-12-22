from asgiref.sync import sync_to_async
from django.contrib.auth import get_user_model
from django.test import override_settings
from django.urls import reverse

from gateway.tests.utils.base import GatewayBatchesTestCase
from management.models import Batch, BatchStatus, Token
from mock_api.mock_configs import MockConfig

User = get_user_model()

# The admin pages load CSS via {% static %}; no collectstatic runs in tests.
_RENDER_HTML = override_settings(
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    }
)


@_RENDER_HTML
class BatchAdminReloadTest(GatewayBatchesTestCase):
    """The admin "Reload from upstream" action, served over ASGI as in production."""

    def setUp(self) -> None:
        super().setUp()
        self.admin = User.objects.create_superuser(
            username="admin", email="admin@example.com", password="admin"
        )
        file_id = self._create_jsonl_file()
        self.batch = Batch.objects.create(
            completion_window="24h",
            created_at=1773058900,
            endpoint=self.url_chat,
            id="batch-admin-reload",
            input_file_id=file_id,
            status=BatchStatus.IN_PROGRESS,
            token=Token.objects.get(pk=1),
        )

    async def test_reload_from_upstream(self):
        await self.async_client.aforce_login(self.admin)

        response = await self.async_client.post(
            reverse("admin:management_batch_changelist"),
            {"action": "reload_from_upstream", "_selected_action": [self.batch.id]},
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Successfully reloaded 1 object(s).")
        self.assertNotContains(response, "Reload failed")
        # The mock upstream reports every batch as 'validating'
        batch = await sync_to_async(Batch.objects.get)(pk=self.batch.id)
        self.assertEqual(batch.status, BatchStatus.VALIDATING)

    async def test_reload_links_the_output_file_of_a_completed_batch(self):
        completed = {
            "id": self.batch.id,
            "object": "batch",
            "endpoint": "/v1/chat/completions",
            "input_file_id": self.batch.input_file_id,
            "completion_window": "24h",
            "status": "completed",
            "created_at": 1773058900,
            "completed_at": 1773058903,
            "output_file_id": "file-admin-output",
            "request_counts": {"total": 1, "completed": 1, "failed": 0},
        }
        await self.async_client.aforce_login(self.admin)

        with self.mock_server.patch_external_api(
            f"batches/{self.batch.id}", MockConfig(response_data=completed)
        ):
            await self.async_client.post(
                reverse("admin:management_batch_changelist"),
                {"action": "reload_from_upstream", "_selected_action": [self.batch.id]},
            )

        batch = await Batch.objects.select_related("output_file").aget(pk=self.batch.id)
        self.assertEqual(batch.status, BatchStatus.COMPLETED)
        self.assertEqual(batch.output_file.id, "file-admin-output")
        self.assertEqual(batch.output_file.token_id, self.batch.token_id)
