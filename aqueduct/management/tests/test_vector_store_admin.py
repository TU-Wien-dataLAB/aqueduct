"""Django admin tests for FileObject, VectorStore, and VectorStoreFile upstream deletion."""

import asyncio
from contextlib import contextmanager
from http import HTTPStatus
from unittest.mock import patch

import openai
from asgiref.sync import async_to_sync
from django.conf import settings
from django.contrib import messages
from django.contrib.admin.models import DELETION, LogEntry
from django.contrib.auth import get_user_model
from django.contrib.messages import get_messages
from django.test import override_settings
from django.urls import reverse
from django.utils import timezone

from gateway.config import get_files_api_client
from gateway.tests.utils.base import GatewayFilesTestCase
from management.models import (
    FileObject,
    Token,
    VectorStore,
    VectorStoreFile,
    VectorStoreFileStatus,
    VectorStoreStatus,
)
from mock_api.mock_configs import MockConfig

User = get_user_model()

_ADMIN_TEST_SETTINGS = override_settings(
    AUTHENTICATION_BACKENDS=["django.contrib.auth.backends.ModelBackend"],
    STORAGES={
        "default": {"BACKEND": "django.core.files.storage.FileSystemStorage"},
        "staticfiles": {"BACKEND": "django.contrib.staticfiles.storage.StaticFilesStorage"},
    },
)


@_ADMIN_TEST_SETTINGS
class VectorStoreAdminDeleteTest(GatewayFilesTestCase):
    """Admin deletes must delete selected objects upstream and keep local rows on failure."""

    def setUp(self) -> None:
        super().setUp()
        self.admin_user = User.objects.get(username="Me")
        self.client.force_login(self.admin_user)
        self.token = Token.objects.first()
        assert self.token is not None

    def _create_file_object(self, file_id: str) -> FileObject:
        return FileObject.objects.create(
            id=file_id,
            bytes=128,
            created_at=int(timezone.now().timestamp()),
            filename=f"{file_id}.txt",
            purpose="user_data",
            token=self.token,
            upstream_url=settings.AQUEDUCT_FILES_API_URL or "",
        )

    def _create_vector_store(self, vs_id: str, name: str = "Test Store") -> VectorStore:
        return VectorStore.objects.create(
            id=vs_id,
            token=self.token,
            name=name,
            status=VectorStoreStatus.COMPLETED,
            usage_bytes=0,
            created_at=int(timezone.now().timestamp()),
            upstream_url=settings.AQUEDUCT_FILES_API_URL or "",
        )

    def _create_vector_store_file(self, vs: VectorStore, file_id: str) -> VectorStoreFile:
        now = int(timezone.now().timestamp())
        file_obj = self._create_file_object(file_id)
        return VectorStoreFile.objects.create(
            id=file_id,
            vector_store=vs,
            file_obj=file_obj,
            status=VectorStoreFileStatus.COMPLETED,
            usage_bytes=128,
            created_at=now,
        )

    @contextmanager
    def _record_upstream_deletes(self):
        """Record real HTTP DELETE requests sent to the mock Files API server."""
        deletes: list[tuple[str, int]] = []
        original_send = openai.DefaultAsyncHttpxClient.send

        async def recording_send(client_self, request, *args, **kwargs):
            response = await original_send(client_self, request, *args, **kwargs)
            if request.method == "DELETE":
                deletes.append((request.url.path, response.status_code))
            return response

        with patch.object(
            openai.DefaultAsyncHttpxClient, "send", autospec=True, side_effect=recording_send
        ):
            yield deletes

    def _admin_messages(self, response) -> list[tuple[int, str]]:
        if response.context is not None and "messages" in response.context:
            return [(m.level, str(m)) for m in response.context["messages"]]
        return [(m.level, str(m)) for m in get_messages(response.wsgi_request)]

    def _deletion_log_object_ids(self) -> set[str]:
        return set(
            LogEntry.objects.filter(action_flag=DELETION).values_list("object_id", flat=True)
        )

    def test_vector_store_file_delete_queryset_deletes_all_upstream(self) -> None:
        vs = self._create_vector_store("vs-bulk-files")
        files = [self._create_vector_store_file(vs, f"file-bulk-{i}") for i in range(3)]
        url = reverse("admin:management_vectorstorefile_changelist")

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(
                url,
                {
                    "action": "delete_selected",
                    "_selected_action": [f.pk for f in files],
                    "post": "yes",
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        self.assertEqual(
            set(deletes),
            {(f"/v1/vector_stores/{vs.id}/files/{f.id}", HTTPStatus.OK) for f in files},
        )
        warning_msgs = [
            msg for level, msg in self._admin_messages(response) if level >= messages.WARNING
        ]
        self.assertEqual(warning_msgs, [])

    @async_to_sync
    async def test_vector_store_file_delete_queryset_deletes_all_upstream_over_asgi(self) -> None:
        await self.async_client.aforce_login(self.admin_user)
        vs = await VectorStore.objects.acreate(
            id="vs-asgi-files",
            token=self.token,
            name="ASGI Store",
            status=VectorStoreStatus.COMPLETED,
            usage_bytes=0,
            created_at=int(timezone.now().timestamp()),
            upstream_url=settings.AQUEDUCT_FILES_API_URL,
        )
        file_ids = ["file-asgi-0", "file-asgi-1", "file-asgi-2"]
        now = int(timezone.now().timestamp())
        for fid in file_ids:
            file_obj = await FileObject.objects.acreate(
                id=fid,
                bytes=128,
                created_at=now,
                filename=f"{fid}.txt",
                purpose="user_data",
                token=self.token,
                upstream_url=settings.AQUEDUCT_FILES_API_URL,
            )
            await VectorStoreFile.objects.acreate(
                id=fid,
                vector_store=vs,
                file_obj=file_obj,
                status=VectorStoreFileStatus.COMPLETED,
                usage_bytes=128,
                created_at=now,
            )

        url = reverse("admin:management_vectorstorefile_changelist")
        with self._record_upstream_deletes() as deletes:
            response = await self.async_client.post(
                url, {"action": "delete_selected", "_selected_action": file_ids, "post": "yes"}
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(await VectorStoreFile.objects.acount(), 0)
        self.assertEqual(
            set(deletes), {(f"/v1/vector_stores/{vs.id}/files/{fid}", 200) for fid in file_ids}
        )

    def test_vector_store_delete_model_deletes_files_before_store_upstream(self) -> None:
        vs = self._create_vector_store("vs-single-del")
        files = [self._create_vector_store_file(vs, f"file-single-{i}") for i in range(2)]
        url = reverse("admin:management_vectorstore_delete", args=[vs.pk])

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(url, {"post": "yes"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStore.objects.count(), 0)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        paths = [path for path, status in deletes if status == HTTPStatus.OK]
        self.assertEqual(len(paths), 3)
        store_path = f"/v1/vector_stores/{vs.id}"
        self.assertEqual(paths[-1], store_path)
        self.assertEqual(
            set(paths[:-1]), {f"/v1/vector_stores/{vs.id}/files/{f.id}" for f in files}
        )

    def test_vector_store_delete_queryset_deletes_all_files_and_stores_upstream(self) -> None:
        vs1 = self._create_vector_store("vs-bulk-1", name="Store 1")
        vs2 = self._create_vector_store("vs-bulk-2", name="Store 2")
        f1 = [self._create_vector_store_file(vs1, f"file-vs1-{i}") for i in range(2)]
        f2 = [self._create_vector_store_file(vs2, f"file-vs2-{i}") for i in range(2)]
        url = reverse("admin:management_vectorstore_changelist")

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(
                url,
                {"action": "delete_selected", "_selected_action": [vs1.pk, vs2.pk], "post": "yes"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStore.objects.count(), 0)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        paths = [path for path, status in deletes if status == HTTPStatus.OK]
        expected_paths = {
            f"/v1/vector_stores/{vs1.id}",
            f"/v1/vector_stores/{vs2.id}",
            *(f"/v1/vector_stores/{vs1.id}/files/{f.id}" for f in f1),
            *(f"/v1/vector_stores/{vs2.id}/files/{f.id}" for f in f2),
        }
        self.assertEqual(set(paths), expected_paths)
        for vs, vs_files in ((vs1, f1), (vs2, f2)):
            store_idx = paths.index(f"/v1/vector_stores/{vs.id}")
            for vs_file in vs_files:
                file_idx = paths.index(f"/v1/vector_stores/{vs.id}/files/{vs_file.id}")
                self.assertLess(file_idx, store_idx)

    @async_to_sync
    async def test_vector_store_delete_queryset_deletes_all_upstream_over_asgi(self) -> None:
        await self.async_client.aforce_login(self.admin_user)
        now = int(timezone.now().timestamp())
        vs1 = await VectorStore.objects.acreate(
            id="vs-asgi-1",
            token=self.token,
            name="ASGI 1",
            status=VectorStoreStatus.COMPLETED,
            usage_bytes=0,
            created_at=now,
            upstream_url=settings.AQUEDUCT_FILES_API_URL,
        )
        vs2 = await VectorStore.objects.acreate(
            id="vs-asgi-2",
            token=self.token,
            name="ASGI 2",
            status=VectorStoreStatus.COMPLETED,
            usage_bytes=0,
            created_at=now,
            upstream_url=settings.AQUEDUCT_FILES_API_URL,
        )
        for vs, fid in ((vs1, "file-asgi-vs1"), (vs2, "file-asgi-vs2")):
            file_obj = await FileObject.objects.acreate(
                id=fid,
                bytes=64,
                created_at=now,
                filename=f"{fid}.txt",
                purpose="user_data",
                token=self.token,
                upstream_url=settings.AQUEDUCT_FILES_API_URL,
            )
            await VectorStoreFile.objects.acreate(
                id=fid,
                vector_store=vs,
                file_obj=file_obj,
                status=VectorStoreFileStatus.COMPLETED,
                usage_bytes=64,
                created_at=now,
            )

        url = reverse("admin:management_vectorstore_changelist")
        with self._record_upstream_deletes() as deletes:
            response = await self.async_client.post(
                url,
                {"action": "delete_selected", "_selected_action": [vs1.pk, vs2.pk], "post": "yes"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(await VectorStore.objects.acount(), 0)
        self.assertEqual(await VectorStoreFile.objects.acount(), 0)
        self.assertEqual(
            set(deletes),
            {
                (f"/v1/vector_stores/{vs1.id}/files/file-asgi-vs1", 200),
                (f"/v1/vector_stores/{vs2.id}/files/file-asgi-vs2", 200),
                (f"/v1/vector_stores/{vs1.id}", 200),
                (f"/v1/vector_stores/{vs2.id}", 200),
            },
        )

    def test_vector_store_file_delete_model_deletes_upstream(self) -> None:
        vs = self._create_vector_store("vs-single-file")
        vs_file = self._create_vector_store_file(vs, "file-only-1")
        url = reverse("admin:management_vectorstorefile_delete", args=[vs_file.pk])

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(url, {"post": "yes"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        self.assertEqual(deletes, [(f"/v1/vector_stores/{vs.id}/files/{vs_file.id}", 200)])

    def test_vector_store_file_delete_warns_and_keeps_failed_rows_for_retry(self) -> None:
        vs = self._create_vector_store("vs-fail-files")
        files = [self._create_vector_store_file(vs, f"file-fail-{i}") for i in range(3)]
        failing_path = f"vector_stores/{vs.id}/files/file-fail-1"
        url = reverse("admin:management_vectorstorefile_changelist")

        with (
            self.mock_server.patch_external_api(
                failing_path, MockConfig(status_code=500, response_data={"error": "upstream boom"})
            ),
            self._record_upstream_deletes() as deletes,
        ):
            response = self.client.post(
                url,
                {
                    "action": "delete_selected",
                    "_selected_action": [f.pk for f in files],
                    "post": "yes",
                },
                follow=True,
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            list(VectorStoreFile.objects.values_list("id", flat=True)), ["file-fail-1"]
        )
        self.assertEqual(self._deletion_log_object_ids(), {"file-fail-0", "file-fail-2"})
        succeeded_paths = {path for path, status in deletes if status == HTTPStatus.OK}
        self.assertEqual(
            succeeded_paths,
            {
                f"/v1/vector_stores/{vs.id}/files/file-fail-0",
                f"/v1/vector_stores/{vs.id}/files/file-fail-2",
            },
        )
        all_msgs = self._admin_messages(response)
        warning_msgs = [msg for level, msg in all_msgs if level == messages.WARNING]
        success_msgs = [msg for level, msg in all_msgs if level == messages.SUCCESS]
        self.assertEqual(len(warning_msgs), 1)
        self.assertIn("file-fail-1", warning_msgs[0])
        self.assertNotIn("file-fail-0", warning_msgs[0])
        self.assertNotIn("file-fail-2", warning_msgs[0])
        self.assertEqual(len(success_msgs), 1)
        self.assertIn("2", success_msgs[0])

        # Retrying the remaining row removes it upstream and locally.
        with self._record_upstream_deletes() as retry_deletes:
            retry_resp = self.client.post(
                url,
                {"action": "delete_selected", "_selected_action": ["file-fail-1"], "post": "yes"},
                follow=True,
            )
        self.assertEqual(retry_resp.status_code, 200)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        self.assertEqual(
            retry_deletes, [(f"/v1/vector_stores/{vs.id}/files/file-fail-1", HTTPStatus.OK)]
        )
        retry_warnings = [
            msg for level, msg in self._admin_messages(retry_resp) if level >= messages.WARNING
        ]
        self.assertEqual(retry_warnings, [])

    def test_vector_store_delete_model_warns_and_keeps_failed_store_for_retry(self) -> None:
        vs = self._create_vector_store("vs-fail-store")
        vs_file = self._create_vector_store_file(vs, "file-fail-child")
        url = reverse("admin:management_vectorstore_delete", args=[vs.pk])

        with (
            self.mock_server.patch_external_api(
                f"vector_stores/{vs.id}",
                MockConfig(status_code=500, response_data={"error": "upstream boom"}),
            ),
            self._record_upstream_deletes() as deletes,
        ):
            response = self.client.post(url, {"post": "yes"}, follow=True)

        self.assertEqual(response.status_code, 200)
        # Child file succeeded upstream so it is pruned locally; store failed so it stays for retry.
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        self.assertEqual(list(VectorStore.objects.values_list("id", flat=True)), [vs.id])
        self.assertEqual(self._deletion_log_object_ids(), set())
        self.assertIn((f"/v1/vector_stores/{vs.id}/files/{vs_file.id}", HTTPStatus.OK), deletes)
        all_msgs = self._admin_messages(response)
        warning_msgs = [msg for level, msg in all_msgs if level == messages.WARNING]
        success_msgs = [msg for level, msg in all_msgs if level == messages.SUCCESS]
        self.assertEqual(len(warning_msgs), 1)
        self.assertIn(vs.id, warning_msgs[0])
        self.assertEqual(success_msgs, [])

        # Retrying deletes only the store upstream and removes the local record.
        with self._record_upstream_deletes() as retry_deletes:
            retry_resp = self.client.post(url, {"post": "yes"}, follow=True)
        self.assertEqual(retry_resp.status_code, 200)
        self.assertEqual(VectorStore.objects.count(), 0)
        self.assertEqual(retry_deletes, [(f"/v1/vector_stores/{vs.id}", HTTPStatus.OK)])
        self.assertEqual(self._deletion_log_object_ids(), {vs.id})
        retry_success = [
            msg for level, msg in self._admin_messages(retry_resp) if level == messages.SUCCESS
        ]
        self.assertEqual(len(retry_success), 1)

    def test_vector_store_delete_queryset_keeps_failed_rows_and_retries_cleanly(self) -> None:
        vs1 = self._create_vector_store("vs-qfail-1", name="Store 1")
        vs2 = self._create_vector_store("vs-qfail-2", name="Store 2")
        vs3 = self._create_vector_store("vs-qfail-3", name="Store 3")
        f1_fail = self._create_vector_store_file(vs1, "file-qfail-1")
        f1_ok = self._create_vector_store_file(vs1, "file-qfail-1-ok")
        f2 = self._create_vector_store_file(vs2, "file-qfail-2")
        f3 = self._create_vector_store_file(vs3, "file-qfail-3")
        url = reverse("admin:management_vectorstore_changelist")

        with (
            self.mock_server.patch_external_api(
                f"vector_stores/{vs1.id}/files/{f1_fail.id}",
                MockConfig(status_code=500, response_data={"error": "file boom"}),
            ),
            self.mock_server.patch_external_api(
                f"vector_stores/{vs2.id}",
                MockConfig(status_code=500, response_data={"error": "store boom"}),
            ),
            self._record_upstream_deletes() as deletes,
        ):
            response = self.client.post(
                url,
                {
                    "action": "delete_selected",
                    "_selected_action": [vs1.pk, vs2.pk, vs3.pk],
                    "post": "yes",
                },
                follow=True,
            )

        self.assertEqual(response.status_code, 200)
        # vs3 deleted; vs1 (with f1_fail only) and vs2 (with no files left) retained for retry.
        self.assertEqual(set(VectorStore.objects.values_list("id", flat=True)), {vs1.id, vs2.id})
        self.assertEqual(list(VectorStoreFile.objects.values_list("id", flat=True)), [f1_fail.id])
        self.assertEqual(self._deletion_log_object_ids(), {vs3.id})

        attempted_paths = {path for path, _ in deletes}
        self.assertNotIn(f"/v1/vector_stores/{vs1.id}", attempted_paths)
        succeeded_paths = {path for path, status in deletes if status == HTTPStatus.OK}
        self.assertEqual(
            succeeded_paths,
            {
                f"/v1/vector_stores/{vs1.id}/files/{f1_ok.id}",
                f"/v1/vector_stores/{vs2.id}/files/{f2.id}",
                f"/v1/vector_stores/{vs3.id}/files/{f3.id}",
                f"/v1/vector_stores/{vs3.id}",
            },
        )
        all_msgs = self._admin_messages(response)
        warning_msgs = [msg for level, msg in all_msgs if level == messages.WARNING]
        success_msgs = [msg for level, msg in all_msgs if level == messages.SUCCESS]
        self.assertEqual(len(warning_msgs), 2)
        self.assertTrue(any(f1_fail.id in msg for msg in warning_msgs))
        self.assertTrue(any(vs2.id in msg for msg in warning_msgs))
        self.assertEqual(len(success_msgs), 1)
        self.assertIn("1", success_msgs[0])

        # Retry the remaining stores; simulate vs2 already gone upstream (404).
        with (
            self.mock_server.patch_external_api(
                f"vector_stores/{vs2.id}",
                MockConfig(status_code=404, response_data={"error": {"message": "Not found"}}),
            ),
            self._record_upstream_deletes() as retry_deletes,
        ):
            retry_resp = self.client.post(
                url,
                {"action": "delete_selected", "_selected_action": [vs1.pk, vs2.pk], "post": "yes"},
                follow=True,
            )

        self.assertEqual(retry_resp.status_code, 200)
        self.assertEqual(VectorStore.objects.count(), 0)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        self.assertEqual(
            set(retry_deletes),
            {
                (f"/v1/vector_stores/{vs1.id}/files/{f1_fail.id}", HTTPStatus.OK),
                (f"/v1/vector_stores/{vs1.id}", HTTPStatus.OK),
                (f"/v1/vector_stores/{vs2.id}", HTTPStatus.NOT_FOUND),
            },
        )
        retry_warnings = [
            msg for level, msg in self._admin_messages(retry_resp) if level >= messages.WARNING
        ]
        self.assertEqual(retry_warnings, [])

    def test_vector_store_file_delete_model_warns_and_keeps_on_upstream_failure(self) -> None:
        vs = self._create_vector_store("vs-single-fail")
        vs_file = self._create_vector_store_file(vs, "file-single-fail")
        url = reverse("admin:management_vectorstorefile_delete", args=[vs_file.pk])

        with self.mock_server.patch_external_api(
            f"vector_stores/{vs.id}/files/{vs_file.id}",
            MockConfig(status_code=500, response_data={"error": "boom"}),
        ):
            response = self.client.post(url, {"post": "yes"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStoreFile.objects.count(), 1)
        self.assertEqual(self._deletion_log_object_ids(), set())
        all_msgs = self._admin_messages(response)
        warning_msgs = [msg for level, msg in all_msgs if level == messages.WARNING]
        success_msgs = [msg for level, msg in all_msgs if level == messages.SUCCESS]
        self.assertEqual(len(warning_msgs), 1)
        self.assertIn(vs_file.id, warning_msgs[0])
        self.assertEqual(success_msgs, [])

    def test_bulk_delete_all_failures_emits_no_success_message_or_log_entry(self) -> None:
        f1 = self._create_file_object("file-allfail-1")
        f2 = self._create_file_object("file-allfail-2")
        url = reverse("admin:management_fileobject_changelist")

        with (
            self.mock_server.patch_external_api(
                f"files/{f1.id}", MockConfig(status_code=500, response_data={"error": "boom 1"})
            ),
            self.mock_server.patch_external_api(
                f"files/{f2.id}", MockConfig(status_code=500, response_data={"error": "boom 2"})
            ),
        ):
            response = self.client.post(
                url,
                {"action": "delete_selected", "_selected_action": [f1.pk, f2.pk], "post": "yes"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(set(FileObject.objects.values_list("id", flat=True)), {f1.id, f2.id})
        self.assertEqual(self._deletion_log_object_ids(), set())
        all_msgs = self._admin_messages(response)
        self.assertEqual([m for lvl, m in all_msgs if lvl == messages.SUCCESS], [])
        warning_msgs = [m for lvl, m in all_msgs if lvl == messages.WARNING]
        self.assertEqual(len(warning_msgs), 1)
        self.assertIn(f1.id, warning_msgs[0])
        self.assertIn(f2.id, warning_msgs[0])

    def test_delete_selected_confirmation_page_sends_no_upstream_deletes(self) -> None:
        file_obj = self._create_file_object("file-confirm-only")
        url = reverse("admin:management_fileobject_changelist")

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(
                url, {"action": "delete_selected", "_selected_action": [file_obj.pk]}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(deletes, [])
        self.assertTrue(FileObject.objects.filter(pk=file_obj.pk).exists())

    def test_file_object_delete_model_deletes_upstream(self) -> None:
        file_obj = self._create_file_object("file-admin-single")
        url = reverse("admin:management_fileobject_delete", args=[file_obj.pk])

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(url, {"post": "yes"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(FileObject.objects.count(), 0)
        self.assertEqual(deletes, [(f"/v1/files/{file_obj.id}", HTTPStatus.OK)])
        self.assertEqual(self._deletion_log_object_ids(), {file_obj.id})
        warning_msgs = [
            msg for level, msg in self._admin_messages(response) if level >= messages.WARNING
        ]
        self.assertEqual(warning_msgs, [])

    def test_file_object_delete_model_warns_and_keeps_on_upstream_failure(self) -> None:
        file_obj = self._create_file_object("file-admin-single-fail")
        url = reverse("admin:management_fileobject_delete", args=[file_obj.pk])

        with self.mock_server.patch_external_api(
            f"files/{file_obj.id}", MockConfig(status_code=500, response_data={"error": "boom"})
        ):
            response = self.client.post(url, {"post": "yes"})

        self.assertEqual(response.status_code, 302)
        self.assertTrue(FileObject.objects.filter(pk=file_obj.pk).exists())
        self.assertEqual(self._deletion_log_object_ids(), set())
        all_msgs = self._admin_messages(response)
        self.assertEqual([m for lvl, m in all_msgs if lvl == messages.SUCCESS], [])
        warning_msgs = [m for lvl, m in all_msgs if lvl == messages.WARNING]
        self.assertEqual(len(warning_msgs), 1)
        self.assertIn(file_obj.id, warning_msgs[0])

    def test_file_object_delete_queryset_deletes_all_upstream(self) -> None:
        files = [self._create_file_object(f"file-admin-bulk-{i}") for i in range(3)]
        url = reverse("admin:management_fileobject_changelist")

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(
                url,
                {
                    "action": "delete_selected",
                    "_selected_action": [f.pk for f in files],
                    "post": "yes",
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(FileObject.objects.count(), 0)
        self.assertEqual(set(deletes), {(f"/v1/files/{f.id}", HTTPStatus.OK) for f in files})
        warning_msgs = [
            msg for level, msg in self._admin_messages(response) if level >= messages.WARNING
        ]
        self.assertEqual(warning_msgs, [])

    @async_to_sync
    async def test_file_object_delete_queryset_deletes_all_upstream_over_asgi(self) -> None:
        await self.async_client.aforce_login(self.admin_user)
        file_ids = ["file-admin-asgi-0", "file-admin-asgi-1", "file-admin-asgi-2"]
        now = int(timezone.now().timestamp())
        for fid in file_ids:
            await FileObject.objects.acreate(
                id=fid,
                bytes=128,
                created_at=now,
                filename=f"{fid}.txt",
                purpose="user_data",
                token=self.token,
                upstream_url=settings.AQUEDUCT_FILES_API_URL,
            )

        url = reverse("admin:management_fileobject_changelist")
        with self._record_upstream_deletes() as deletes:
            response = await self.async_client.post(
                url, {"action": "delete_selected", "_selected_action": file_ids, "post": "yes"}
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(await FileObject.objects.acount(), 0)
        self.assertEqual(set(deletes), {(f"/v1/files/{fid}", HTTPStatus.OK) for fid in file_ids})

    def test_file_object_delete_queryset_warns_and_keeps_failed_rows_for_retry(self) -> None:
        files = [self._create_file_object(f"file-admin-qfail-{i}") for i in range(3)]
        url = reverse("admin:management_fileobject_changelist")

        with (
            self.mock_server.patch_external_api(
                "files/file-admin-qfail-1",
                MockConfig(status_code=500, response_data={"error": "upstream boom"}),
            ),
            self._record_upstream_deletes() as deletes,
        ):
            response = self.client.post(
                url,
                {
                    "action": "delete_selected",
                    "_selected_action": [f.pk for f in files],
                    "post": "yes",
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(
            list(FileObject.objects.values_list("id", flat=True)), ["file-admin-qfail-1"]
        )
        self.assertEqual(
            self._deletion_log_object_ids(), {"file-admin-qfail-0", "file-admin-qfail-2"}
        )
        succeeded_paths = {path for path, status in deletes if status == HTTPStatus.OK}
        self.assertEqual(
            succeeded_paths, {"/v1/files/file-admin-qfail-0", "/v1/files/file-admin-qfail-2"}
        )
        all_msgs = self._admin_messages(response)
        warning_msgs = [msg for level, msg in all_msgs if level == messages.WARNING]
        success_msgs = [msg for level, msg in all_msgs if level == messages.SUCCESS]
        self.assertEqual(len(warning_msgs), 1)
        self.assertIn("file-admin-qfail-1", warning_msgs[0])
        self.assertEqual(len(success_msgs), 1)
        self.assertIn("2", success_msgs[0])

    @override_settings(AQUEDUCT_FILES_API_URL=None)
    def test_file_object_delete_skips_upstream_when_files_api_unconfigured(self) -> None:
        file_obj = self._create_file_object("file-no-files-api")
        url = reverse("admin:management_fileobject_delete", args=[file_obj.pk])

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(url, {"post": "yes"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(FileObject.objects.count(), 0)
        self.assertEqual(deletes, [])
        warning_msgs = [
            msg for level, msg in self._admin_messages(response) if level >= messages.WARNING
        ]
        self.assertEqual(warning_msgs, [])

    def test_file_object_bulk_delete_caps_upstream_concurrency(self) -> None:
        files = [self._create_file_object(f"file-obj-cap-{i}") for i in range(6)]

        in_flight = 0
        max_in_flight = 0
        deletes: list[str] = []
        original_send = openai.DefaultAsyncHttpxClient.send

        async def throttled_send(client_self, request, *args, **kwargs):
            nonlocal in_flight, max_in_flight
            if request.method == "DELETE":
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                try:
                    await asyncio.sleep(0.02)
                    response = await original_send(client_self, request, *args, **kwargs)
                    deletes.append(request.url.path)
                    return response
                finally:
                    in_flight -= 1
            return await original_send(client_self, request, *args, **kwargs)

        url = reverse("admin:management_fileobject_changelist")
        with (
            patch("management.admin._UPSTREAM_DELETE_CONCURRENCY", 2),
            patch.object(
                openai.DefaultAsyncHttpxClient, "send", autospec=True, side_effect=throttled_send
            ),
        ):
            response = self.client.post(
                url,
                {
                    "action": "delete_selected",
                    "_selected_action": [f.pk for f in files],
                    "post": "yes",
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(FileObject.objects.count(), 0)
        self.assertEqual(len(deletes), 6)
        self.assertEqual(max_in_flight, 2)

    def test_admin_deletes_treat_upstream_404_as_success(self) -> None:
        not_found = MockConfig(
            status_code=404, response_data={"error": {"message": "No such resource"}}
        )
        file_obj = self._create_file_object("file-gone-404")
        vs = self._create_vector_store("vs-gone-404")
        vs_file = self._create_vector_store_file(vs, "vsf-gone-404")
        vs_single = self._create_vector_store("vs-single-404")
        vs_single_file = self._create_vector_store_file(vs_single, "vsf-single-404")

        with (
            self.mock_server.patch_external_api(f"files/{file_obj.id}", not_found),
            self.mock_server.patch_external_api(
                f"vector_stores/{vs.id}/files/{vs_file.id}", not_found
            ),
            self.mock_server.patch_external_api(
                f"vector_stores/{vs_single.id}/files/{vs_single_file.id}", not_found
            ),
            self.mock_server.patch_external_api(f"vector_stores/{vs_single.id}", not_found),
        ):
            r_file = self.client.post(
                reverse("admin:management_fileobject_delete", args=[file_obj.pk]),
                {"post": "yes"},
                follow=True,
            )
            r_vsf = self.client.post(
                reverse("admin:management_vectorstorefile_delete", args=[vs_file.pk]),
                {"post": "yes"},
                follow=True,
            )
            r_vs = self.client.post(
                reverse("admin:management_vectorstore_delete", args=[vs_single.pk]),
                {"post": "yes"},
                follow=True,
            )

        for resp in (r_file, r_vsf, r_vs):
            self.assertEqual(resp.status_code, 200)
            all_msgs = self._admin_messages(resp)
            self.assertEqual([m for lvl, m in all_msgs if lvl >= messages.WARNING], [])
            self.assertEqual(len([m for lvl, m in all_msgs if lvl == messages.SUCCESS]), 1)

        self.assertFalse(FileObject.objects.filter(pk=file_obj.pk).exists())
        self.assertFalse(VectorStoreFile.objects.filter(pk=vs_file.pk).exists())
        self.assertFalse(VectorStore.objects.filter(pk=vs_single.pk).exists())

    @async_to_sync
    async def test_adelete_upstream_treats_404_as_success_regardless_of_raise_on_error(
        self,
    ) -> None:
        not_found = MockConfig(
            status_code=404, response_data={"error": {"message": "Already deleted"}}
        )
        now = int(timezone.now().timestamp())
        file_obj = await FileObject.objects.acreate(
            id="file-unit-404",
            bytes=64,
            created_at=now,
            filename="gone.txt",
            purpose="user_data",
            token=self.token,
            upstream_url=settings.AQUEDUCT_FILES_API_URL or "",
        )
        vs = await VectorStore.objects.acreate(
            id="vs-unit-404",
            token=self.token,
            name="Gone Store",
            status=VectorStoreStatus.COMPLETED,
            usage_bytes=0,
            created_at=now,
            upstream_url=settings.AQUEDUCT_FILES_API_URL or "",
        )
        vs_file = await VectorStoreFile.objects.acreate(
            id="vsf-unit-404",
            vector_store=vs,
            file_obj=file_obj,
            status=VectorStoreFileStatus.COMPLETED,
            usage_bytes=64,
            created_at=now,
        )

        with (
            self.mock_server.patch_external_api(f"files/{file_obj.id}", not_found),
            self.mock_server.patch_external_api(f"vector_stores/{vs.id}", not_found),
            self.mock_server.patch_external_api(
                f"vector_stores/{vs.id}/files/{vs_file.id}", not_found
            ),
        ):
            async with get_files_api_client() as client:
                for obj in (file_obj, vs_file, vs):
                    self.assertTrue(await obj.adelete_upstream(client, raise_on_error=True))
                    self.assertTrue(await obj.adelete_upstream(client, raise_on_error=False))

    def test_sequential_admin_deletes_succeed(self) -> None:
        vs = self._create_vector_store("vs-seq")
        f1 = self._create_vector_store_file(vs, "file-seq-1")
        f2 = self._create_vector_store_file(vs, "file-seq-2")

        with self._record_upstream_deletes() as deletes:
            r1 = self.client.post(
                reverse("admin:management_vectorstorefile_delete", args=[f1.pk]), {"post": "yes"}
            )
            r2 = self.client.post(
                reverse("admin:management_vectorstorefile_delete", args=[f2.pk]), {"post": "yes"}
            )

        self.assertEqual(r1.status_code, 302)
        self.assertEqual(r2.status_code, 302)
        self.assertEqual(
            deletes,
            [
                (f"/v1/vector_stores/{vs.id}/files/{f1.id}", 200),
                (f"/v1/vector_stores/{vs.id}/files/{f2.id}", 200),
            ],
        )

    @override_settings(AQUEDUCT_FILES_API_URL=None)
    def test_delete_skips_upstream_when_files_api_unconfigured(self) -> None:
        vs = self._create_vector_store("vs-no-files-api")
        self._create_vector_store_file(vs, "file-no-files-api")
        url = reverse("admin:management_vectorstore_delete", args=[vs.pk])

        with self._record_upstream_deletes() as deletes:
            response = self.client.post(url, {"post": "yes"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStore.objects.count(), 0)
        self.assertEqual(deletes, [])
        warning_msgs = [
            msg for level, msg in self._admin_messages(response) if level >= messages.WARNING
        ]
        self.assertEqual(warning_msgs, [])

    def test_bulk_delete_caps_upstream_concurrency(self) -> None:
        vs1 = self._create_vector_store("vs-cap-1", name="Cap 1")
        vs2 = self._create_vector_store("vs-cap-2", name="Cap 2")
        for i in range(4):
            self._create_vector_store_file(vs1, f"file-cap-1-{i}")
            self._create_vector_store_file(vs2, f"file-cap-2-{i}")

        in_flight = 0
        max_in_flight = 0
        deletes: list[str] = []
        original_send = openai.DefaultAsyncHttpxClient.send

        async def throttled_send(client_self, request, *args, **kwargs):
            nonlocal in_flight, max_in_flight
            if request.method == "DELETE":
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                try:
                    await asyncio.sleep(0.02)
                    response = await original_send(client_self, request, *args, **kwargs)
                    deletes.append(request.url.path)
                    return response
                finally:
                    in_flight -= 1
            return await original_send(client_self, request, *args, **kwargs)

        url = reverse("admin:management_vectorstore_changelist")
        with (
            patch("management.admin._UPSTREAM_DELETE_CONCURRENCY", 2),
            patch.object(
                openai.DefaultAsyncHttpxClient, "send", autospec=True, side_effect=throttled_send
            ),
        ):
            response = self.client.post(
                url,
                {"action": "delete_selected", "_selected_action": [vs1.pk, vs2.pk], "post": "yes"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStore.objects.count(), 0)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        self.assertEqual(len(deletes), 10)
        self.assertEqual(max_in_flight, 2)

    def test_file_bulk_delete_caps_upstream_concurrency(self) -> None:
        vs = self._create_vector_store("vs-file-cap")
        files = [self._create_vector_store_file(vs, f"file-fcap-{i}") for i in range(6)]

        in_flight = 0
        max_in_flight = 0
        deletes: list[str] = []
        original_send = openai.DefaultAsyncHttpxClient.send

        async def throttled_send(client_self, request, *args, **kwargs):
            nonlocal in_flight, max_in_flight
            if request.method == "DELETE":
                in_flight += 1
                max_in_flight = max(max_in_flight, in_flight)
                try:
                    await asyncio.sleep(0.02)
                    response = await original_send(client_self, request, *args, **kwargs)
                    deletes.append(request.url.path)
                    return response
                finally:
                    in_flight -= 1
            return await original_send(client_self, request, *args, **kwargs)

        url = reverse("admin:management_vectorstorefile_changelist")
        with (
            patch("management.admin._UPSTREAM_DELETE_CONCURRENCY", 2),
            patch.object(
                openai.DefaultAsyncHttpxClient, "send", autospec=True, side_effect=throttled_send
            ),
        ):
            response = self.client.post(
                url,
                {
                    "action": "delete_selected",
                    "_selected_action": [f.pk for f in files],
                    "post": "yes",
                },
            )

        self.assertEqual(response.status_code, 302)
        self.assertEqual(VectorStoreFile.objects.count(), 0)
        self.assertEqual(len(deletes), 6)
        self.assertEqual(max_in_flight, 2)
