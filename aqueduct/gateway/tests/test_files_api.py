import json
from datetime import timedelta
from http import HTTPStatus
from unittest.mock import patch

import openai
from django.conf import settings
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, override_settings
from django.urls import reverse
from django.utils import timezone
from openai.types import FileObject

from aqueduct.celery import delete_expired_files_and_batches
from gateway.config import get_router_config
from gateway.decorators.files import extract_preview
from gateway.tests.utils import _build_chat_headers
from gateway.tests.utils.base import GatewayFilesTestCase
from management.models import (
    AccessEffect,
    AccessRule,
    Org,
    Resource,
    ResourceKind,
    ServiceAccount,
    Team,
    Token,
    VectorStore,
)
from management.models import FileObject as FileObjectModel
from mock_api.mock_configs import MockConfig

User = get_user_model()


class TestFilesAPI(GatewayFilesTestCase):
    @classmethod
    def setUpTestData(cls):
        cls.token = Token.objects.get(key_hash=Token._hash_key(cls.AQUEDUCT_ACCESS_TOKEN))

    def test_file_lifecycle(self):
        """Test uploading, listing, retrieving, downloading, and deleting a file."""
        content = (
            b'{"custom_id": "bar"}\n{"custom_id": "123"}\n'
            b'{"custom_id": "baz"}\n{"custom_id": "1234"}\n'
        )
        upload_file = SimpleUploadedFile("test.jsonl", content, content_type="application/jsonl")

        # Upload file
        response = self.client.post(
            self.url_files, {"file": upload_file, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(response.status_code, 200, f"Upload failed: {response.json()}")
        upload_data = response.json()
        file_id = upload_data["id"]
        file_obj = FileObjectModel.objects.get()
        self.assertEqual(file_obj.id, file_id)
        self.assertEqual(file_obj.purpose, "batch")

        # List files
        response = self.client.get(self.url_files, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        list_data = response.json()
        self.assertEqual(len(list_data["data"]), 1)
        self.assertIn(file_id, [f["id"] for f in list_data["data"]])

        # Retrieve file metadata
        file_url = reverse("gateway:file", kwargs={"file_id": file_id})
        response = self.client.get(file_url, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        meta_data = response.json()
        self.assertEqual(meta_data["filename"], upload_data["filename"])

        # Download file content
        # Note: Content may be reformatted by the processing decorator (whitespace normalization)
        content_url = reverse("gateway:file_content", kwargs={"file_id": file_id})
        response = self.client.get(content_url, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        # Verify files contain the same custom_ids in order
        response_lines = response.content.splitlines()
        original_lines = content.splitlines()
        self.assertEqual(len(response_lines), len(original_lines))
        for resp_line, orig_line in zip(response_lines, original_lines, strict=True):
            resp_data = json.loads(resp_line)
            orig_data = json.loads(orig_line)
            self.assertEqual(resp_data["custom_id"], orig_data["custom_id"])

        # Delete file
        response = self.client.delete(file_url, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        delete_data = response.json()
        self.assertTrue(delete_data.get("deleted"))
        self.assertEqual(FileObjectModel.objects.filter(id=file_id).count(), 0)

        # Ensure file is no longer listed
        response = self.client.get(self.url_files, headers=self.headers)
        self.assertEqual(response.status_code, 200)
        list_data = response.json()
        self.assertEqual(len(list_data["data"]), 0)
        self.assertNotIn(file_id, [f["id"] for f in list_data["data"]])

    def test_validation_errors(self):
        """Missing or bad parameters should return 400."""
        # Missing both file and purpose
        resp = self.client.post(self.url_files, {}, headers=self.headers)
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "file: Field required, purpose: Field required", resp.json()["error"]["message"]
        )
        # Missing file only
        resp = self.client.post(self.url_files, {"purpose": "batch"}, headers=self.headers)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("file: Field required", resp.json()["error"]["message"])
        # Missing purpose only
        f = SimpleUploadedFile("a.jsonl", b"{}\n", content_type="application/json")
        resp = self.client.post(self.url_files, {"file": f}, headers=self.headers)
        self.assertEqual(resp.status_code, 400)
        self.assertIn("purpose: Field required", resp.json()["error"]["message"])

    def test_unsupported_purpose_and_bad_extension(self):
        """Unsupported purpose or wrong file extension yields 400."""
        good = SimpleUploadedFile("ok.jsonl", b"{}\n", content_type="application/json")
        # unsupported purpose
        resp = self.client.post(
            self.url_files, {"file": good, "purpose": "fine-tune"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "purpose: Input should be 'assistants', 'batch' or 'user_data'",
            resp.json()["error"]["message"],
        )
        # wrong extension
        bad = SimpleUploadedFile("nope.txt", b"{}\n", content_type="text/plain")
        resp = self.client.post(
            self.url_files, {"file": bad, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "Only .jsonl files are currently supported for purpose 'batch'",
            resp.json()["error"]["message"],
        )

    def test_user_data_purpose(self):
        """File with purpose user_data should return 200."""
        good = SimpleUploadedFile("ok.jsonl", b"{}\n", content_type="application/json")
        resp = self.client.post(
            self.url_files, {"file": good, "purpose": "user_data"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 200)
        file_obj = FileObjectModel.objects.get()
        self.assertEqual(file_obj.purpose, "user_data")

    @override_settings(AQUEDUCT_FILES_API_MAX_FILE_SIZE_MB=1)
    def test_oversize_file(self):
        """File bigger than `AQUEDUCT_FILES_API_MAX_FILE_SIZE_MB` should be rejected."""
        max_mb = settings.AQUEDUCT_FILES_API_MAX_FILE_SIZE_MB
        big = b"a" * (max_mb * 1024 * 1024 + 1)
        f = SimpleUploadedFile("big.jsonl", big, content_type="application/json")
        resp = self.client.post(
            self.url_files, {"file": f, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 413)
        self.assertIn("File 'file' exceeds maximum size", resp.json()["error"]["message"])

    @override_settings(AQUEDUCT_FILES_API_MAX_TOTAL_SIZE_MB=1)
    def test_exceeded_total_files_size(self):
        """Uploading files with total size bigger than limit should fail."""
        content = b"a" * (600 * 1024)  # 600 kB => two such files exceed the limit of 1 MB
        data = {
            "test_file_1": SimpleUploadedFile("test_file_1.txt", content),
            "test_file_2": SimpleUploadedFile("test_file_2.txt", content),
            "purpose": "user_data",
        }

        # Upload files
        resp = self.client.post(self.url_files, data, headers=self.headers)
        self.assertEqual(resp.status_code, 413)
        self.assertIn("Total file size exceeds maximum of 1MB", resp.json()["error"]["message"])

    @override_settings(AQUEDUCT_FILES_API_MAX_PER_TOKEN_SIZE_MB=1)
    def test_exceeded_storage_per_token(self):
        """Uploading a file when total storage per token is exceeded should fail."""
        token = Token.objects.first()

        # Setup: Create some files assigned to the token; 1 MB in total
        FileObjectModel.objects.bulk_create(
            [
                FileObjectModel(
                    id="file-storage-1",
                    bytes=512 * 1024,
                    created_at=42,
                    token=token,
                    purpose="batch",
                    preview="",
                ),
                FileObjectModel(
                    id="file-storage-2",
                    bytes=512 * 1024,
                    created_at=43,
                    token=token,
                    purpose="batch",
                    preview="",
                ),
            ]
        )

        content = b"a" * 1024  # 1 kB
        upload_file = SimpleUploadedFile("test.jsonl", content, content_type="application/jsonl")
        # Upload file
        resp = self.client.post(
            self.url_files, {"file": upload_file, "purpose": "user_data"}, headers=self.headers
        )

        self.assertEqual(resp.status_code, 413, resp.json())
        error = resp.json()["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertIn("Total files size exceeds 1MB limit", error["message"])

    def test_not_found_cases(self):
        """GET/DELETE on nonexistent file returns 404."""
        nonexistent_file_url = reverse("gateway:file", kwargs={"file_id": "nonexistent"})
        nonexistent_content_url = reverse("gateway:file_content", kwargs={"file_id": "nonexistent"})

        for method in ("get", "delete"):
            resp = getattr(self.client, method)(nonexistent_file_url, headers=self.headers)
            self.assertEqual(resp.status_code, 404)
        resp = self.client.get(nonexistent_content_url, headers=self.headers)
        self.assertEqual(resp.status_code, 404)

    def test_list_empty_and_bulk_operations(self):
        """Listing on empty, multiple uploads, and deletion among many."""

        # Initially empty
        resp = self.client.get(self.url_files, headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["data"], [])

        # Upload several files
        file_data = {
            "filename": "test.jsonl",
            "bytes": 100,
            "purpose": "batch",
            "created_at": 1741476542,
            "expires_at": None,
            "status": "processed",
            "status_details": None,
            "object": "file",
        }

        ids = []
        for i, name in enumerate(["a.jsonl", "b.jsonl", "c.jsonl"]):
            mock_resp = MockConfig(
                response_data=FileObject(id=f"file-mock-{i}", **file_data).model_dump()
            )
            f = SimpleUploadedFile(name, b'{"custom_id": "bar"}\n', content_type="application/json")
            with self.mock_server.patch_external_api(self.url_files, mock_resp):
                resp = self.client.post(
                    self.url_files, {"file": f, "purpose": "batch"}, headers=self.headers
                )
            self.assertEqual(resp.status_code, 200)
            ids.append(resp.json()["id"])

        # Confirm all appear and were created in the database
        resp = self.client.get(self.url_files, headers=self.headers)
        resp_ids = [f["id"] for f in resp.json()["data"]]
        self.assertCountEqual(resp_ids, ids)
        data_ids = FileObjectModel.objects.values_list("id", flat=True)
        self.assertCountEqual(data_ids, ids)

        # Delete the middle one and re-list
        mid = ids[1]
        file_url = reverse("gateway:file", kwargs={"file_id": mid})
        resp = self.client.delete(file_url, headers=self.headers)
        self.assertEqual(resp.status_code, 200)
        remaining = [ids[0], ids[2]]
        resp = self.client.get(self.url_files, headers=self.headers)
        resp_ids = [f["id"] for f in resp.json()["data"]]
        self.assertCountEqual(resp_ids, remaining)
        data_ids = FileObjectModel.objects.values_list("id", flat=True)
        self.assertCountEqual(data_ids, remaining)

    def test_expires_at_and_cleanup_task(self):
        """Verify expires_at is set 1 week ahead and expired files get purged."""
        # Upload a file
        content = b'{"custom_id": 1}\n'
        f = SimpleUploadedFile("e.jsonl", content, content_type="application/json")
        resp = self.client.post(
            self.url_files, {"file": f, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 200)
        file_id = resp.json()["id"]
        file_obj = FileObjectModel.objects.get(id=file_id)

        # Simulate expiration in the past and run cleanup task
        expires_ts = file_obj.expires_at
        now_ts = int(timezone.now().timestamp())
        past_ts = int(expires_ts - timedelta(days=8).total_seconds())
        self.assertLess(past_ts, now_ts)
        FileObjectModel.objects.filter(id=file_id).update(expires_at=past_ts)
        delete_expired_files_and_batches()
        # record removed
        self.assertFalse(FileObjectModel.objects.filter(id=file_id).exists())

    def test_cleanup_task_deletes_multiple_expired_files_upstream(self):
        """Deleting multiple expired files must succeed for every file in one event loop."""
        now_ts = int(timezone.now().timestamp())
        past_ts = now_ts - 3600
        future_ts = now_ts + 3600

        expired_ids = [f"file-exp-{i}" for i in range(4)]
        for fid in expired_ids:
            FileObjectModel.objects.create(
                id=fid,
                bytes=64,
                created_at=past_ts - 60,
                expires_at=past_ts,
                filename=f"{fid}.jsonl",
                purpose="batch",
                token=self.token,
                upstream_url=settings.AQUEDUCT_FILES_API_URL or "",
            )
        active = FileObjectModel.objects.create(
            id="file-active-keep",
            bytes=64,
            created_at=now_ts,
            expires_at=future_ts,
            filename="active.jsonl",
            purpose="batch",
            token=self.token,
            upstream_url=settings.AQUEDUCT_FILES_API_URL or "",
        )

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
            delete_expired_files_and_batches()

        self.assertEqual(set(deletes), {(f"/v1/files/{fid}", HTTPStatus.OK) for fid in expired_ids})
        self.assertEqual(list(FileObjectModel.objects.values_list("id", flat=True)), [active.id])

    def test_cleanup_task_keeps_failed_files_and_removes_404_files(self):
        """Expired cleanup removes 200/404 files locally and keeps 500 failures for retry."""
        now_ts = int(timezone.now().timestamp())
        past_ts = now_ts - 3600
        for fid in ("file-clean-ok", "file-clean-404", "file-clean-500"):
            FileObjectModel.objects.create(
                id=fid,
                bytes=64,
                created_at=past_ts - 60,
                expires_at=past_ts,
                filename=f"{fid}.jsonl",
                purpose="batch",
                token=self.token,
                upstream_url=settings.AQUEDUCT_FILES_API_URL or "",
            )

        with (
            self.mock_server.patch_external_api(
                "files/file-clean-404",
                MockConfig(status_code=404, response_data={"error": {"message": "Not found"}}),
            ),
            self.mock_server.patch_external_api(
                "files/file-clean-500",
                MockConfig(status_code=500, response_data={"error": "upstream boom"}),
            ),
        ):
            delete_expired_files_and_batches()

        self.assertEqual(
            list(FileObjectModel.objects.values_list("id", flat=True)), ["file-clean-500"]
        )

        # Next scheduled run retries the retained file and cleans it up.
        delete_expired_files_and_batches()
        self.assertEqual(FileObjectModel.objects.count(), 0)

    @override_settings(AQUEDUCT_FILES_API_URL=None)
    def test_cleanup_task_skips_upstream_when_files_api_unconfigured(self):
        """Expired cleanup still removes local records when Files API is not configured."""
        now_ts = int(timezone.now().timestamp())
        past_ts = now_ts - 3600
        FileObjectModel.objects.create(
            id="file-exp-unconfigured",
            bytes=64,
            created_at=past_ts - 60,
            expires_at=past_ts,
            filename="exp.jsonl",
            purpose="batch",
            token=self.token,
        )

        delete_expired_files_and_batches()
        self.assertEqual(FileObjectModel.objects.count(), 0)

    def test_delete_file_upstream_404_removes_local_record(self):
        """DELETE /v1/files/{id} treats upstream 404 as already deleted and cleans up locally."""
        content = b'{"custom_id": 1}\n'
        f = SimpleUploadedFile("gone.jsonl", content, content_type="application/json")
        resp = self.client.post(
            self.url_files, {"file": f, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 200)
        file_id = resp.json()["id"]

        file_url = reverse("gateway:file", kwargs={"file_id": file_id})
        not_found = MockConfig(
            status_code=404, response_data={"error": {"message": "No such File object"}}
        )
        with self.mock_server.patch_external_api(file_url, not_found):
            resp = self.client.delete(file_url, headers=self.headers)

        self.assertEqual(resp.status_code, HTTPStatus.OK)
        self.assertEqual(resp.json(), {"id": file_id, "object": "file", "deleted": True})
        self.assertFalse(FileObjectModel.objects.filter(id=file_id).exists())

    def test_batch_duplicate_custom_ids(self):
        bad = SimpleUploadedFile(
            "bad.jsonl",
            b'{"custom_id": "bar"}\n{"custom_id": "bar"}\n',
            content_type="application/json",
        )
        # unsupported purpose
        resp = self.client.post(
            self.url_files, {"file": bad, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "Batch file validation failed: Duplicate custom_id found at line 2",
            resp.json()["error"]["message"],
        )

    def test_batch_no_custom_ids(self):
        bad = SimpleUploadedFile(
            "bad.jsonl",
            b'{"custom_id": "bar"}\n{"something_id": "bar"}\n',
            content_type="application/json",
        )
        # unsupported purpose
        resp = self.client.post(
            self.url_files, {"file": bad, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "Batch file validation failed: No custom_id found at line 2",
            resp.json()["error"]["message"],
        )

    def test_batch_invalid_json(self):
        bad = SimpleUploadedFile(
            "bad.jsonl", b'{"custom_id": "bar"}\nnot json\n', content_type="application/json"
        )
        # unsupported purpose
        resp = self.client.post(
            self.url_files, {"file": bad, "purpose": "batch"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 400)
        self.assertIn(
            "Batch file validation failed: Invalid JSON at line 2", resp.json()["error"]["message"]
        )

    def test_service_account_file_operations(self):
        """Test that the files API works with service account tokens."""
        # Create a new service account token belonging to one of the team members
        team = Team.objects.get(name="Whale")
        service_account = ServiceAccount.objects.create(team=team, name="Test Service Account")
        user = team.member_profiles.last().user
        sa_access_key = "sk-1234whale"
        token = Token.objects.create(
            name="Team Whale Token",
            user=user,
            service_account=service_account,
            key_hash=Token._hash_key(sa_access_key),
            key_preview=Token._generate_preview(sa_access_key),
        )
        headers = _build_chat_headers(sa_access_key)
        headers.pop("Content-Type", None)

        file = SimpleUploadedFile("test.txt", b"test file content", content_type="text/plain")
        resp = self.client.post(
            self.url_files, data={"file": file, "purpose": "user_data"}, headers=headers
        )
        self.assertEqual(resp.status_code, 200, f"Upload failed: {resp.json()}")
        file_id = resp.json()["id"]
        file_obj = FileObjectModel.objects.get()
        self.assertEqual(file_obj.id, file_id)
        self.assertEqual(file_obj.purpose, "user_data")
        self.assertEqual(file_obj.token, token)

        resp = self.client.get(self.url_files, headers=headers)
        self.assertEqual(resp.status_code, 200, f"List failed: {resp.json()}")
        self.assertEqual(len(resp.json()["data"]), 1)

        file_detail_url = reverse("gateway:file", kwargs={"file_id": file_id})
        resp = self.client.get(file_detail_url, headers=headers)
        self.assertEqual(resp.status_code, 200, f"Retrieve failed: {resp.json()}")

        file_content_url = reverse("gateway:file_content", kwargs={"file_id": file_id})
        resp = self.client.get(file_content_url, headers=headers)
        self.assertEqual(resp.status_code, 200, f"Content failed: {resp.content}")

        resp = self.client.delete(file_detail_url, headers=headers)
        self.assertEqual(resp.status_code, 200, f"Delete failed: {resp.json()}")
        self.assertEqual(resp.json()["id"], file_id)
        self.assertIsNone(FileObjectModel.objects.first())

    def test_batch_file_with_unmapped_model_returns_400_with_custom_id(self):
        model_list = get_router_config()["model_list"]
        valid_model_alias = None
        for model in model_list:
            aliases = model.get("model_info", {}).get("aliases", [])
            if aliases:
                valid_model_alias = aliases[0]
                break
        self.assertIsNotNone(
            valid_model_alias, "Router config must include at least one model alias"
        )

        batch_file = SimpleUploadedFile(
            "batch.jsonl",
            (
                '{"custom_id":"good-1","method":"POST","url":"/v1/chat/completions",'
                f'"body":{{"model":"{valid_model_alias}","messages":[{{"role":"user","content":"hi"}}]}}}}\n'
                '{"custom_id":"bad-2","method":"POST","url":"/v1/chat/completions",'
                '"body":{"model":"not-configured-model","messages":[{"role":"user","content":"hi"}]}}\n'
            ).encode(),
            content_type="application/json",
        )

        resp = self.client.post(
            self.url_files, {"file": batch_file, "purpose": "batch"}, headers=self.headers
        )

        self.assertEqual(resp.status_code, 400, resp.json())
        error_message = resp.json()["error"]["message"]
        self.assertIn("bad-2", error_message)
        self.assertIn("not-configured-model", error_message)

    def _upload_batch_lines(self, *bodies: dict, url: str = "/v1/chat/completions"):
        """Upload a batch file with one line per body, custom_ids "line-0", "line-1", ..."""
        content = "".join(
            json.dumps({"custom_id": f"line-{i}", "method": "POST", "url": url, "body": body})
            + "\n"
            for i, body in enumerate(bodies)
        )
        f = SimpleUploadedFile("batch.jsonl", content.encode(), content_type="application/jsonl")
        return self.client.post(
            self.url_files, {"file": f, "purpose": "batch"}, headers=self.headers
        )

    def _chat_body_with_file(self, file_id: str) -> dict:
        content = [{"type": "file", "file": {"file_id": file_id}}, {"type": "text", "text": "hi"}]
        return {"model": self.model, "messages": [{"role": "user", "content": content}]}

    def _responses_body(self, file_id: str, vector_store_id: str) -> dict:
        return {
            "model": self.model,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_file", "file_id": file_id},
                        {"type": "input_text", "text": "hi"},
                    ],
                }
            ],
            "tools": [{"type": "file_search", "vector_store_ids": [vector_store_id]}],
        }

    def _create_resources(self, token: Token, suffix: str) -> tuple[str, str]:
        """Create a file and a vector store owned by `token`, return their IDs."""
        file_obj = FileObjectModel.objects.create(
            id=f"file-{suffix}", token=token, bytes=1, created_at=42, purpose="user_data"
        )
        vs = VectorStore.objects.create(id=f"vs-{suffix}", token=token, name="Store", created_at=42)
        return file_obj.id, vs.id

    def _foreign_token(self) -> Token:
        _, other_user_id = self.create_new_user()
        return Token.objects.get(user_id=other_user_id)

    def test_batch_file_with_foreign_file_id_returns_400_with_custom_id(self):
        foreign_file_id, _ = self._create_resources(self._foreign_token(), "foreign")

        for url, body in [
            ("/v1/chat/completions", self._chat_body_with_file(foreign_file_id)),
            (
                "/v1/responses",
                {
                    "model": self.model,
                    "input": [
                        {
                            "role": "user",
                            "content": [{"type": "input_file", "file_id": foreign_file_id}],
                        }
                    ],
                },
            ),
        ]:
            with self.subTest(url=url):
                resp = self._upload_batch_lines(body, url=url)

                self.assertEqual(resp.status_code, 400, resp.json())
                error_message = resp.json()["error"]["message"]
                self.assertIn("line-0", error_message)
                self.assertIn(f"File '{foreign_file_id}' not found", error_message)
        self.assertEqual(FileObjectModel.objects.count(), 1)  # only the foreign file

    def test_batch_file_with_foreign_vector_store_id_returns_400_with_custom_id(self):
        own_file_id, _ = self._create_resources(self.token, "own")
        _, foreign_vs_id = self._create_resources(self._foreign_token(), "foreign")

        resp = self._upload_batch_lines(
            self._responses_body(own_file_id, foreign_vs_id), url="/v1/responses"
        )

        self.assertEqual(resp.status_code, 400, resp.json())
        error_message = resp.json()["error"]["message"]
        self.assertIn("line-0", error_message)
        self.assertIn(f"Vector store '{foreign_vs_id}' not found", error_message)

    def test_batch_file_with_unvalidatable_reference_returns_400_with_custom_id(self):
        for field in ("previous_response_id", "conversation"):
            with self.subTest(field=field):
                resp = self._upload_batch_lines(
                    {"model": self.model, "input": "hi", field: "resp_or_conv_123"},
                    url="/v1/responses",
                )

                self.assertEqual(resp.status_code, 400, resp.json())
                error_message = resp.json()["error"]["message"]
                self.assertIn("line-0", error_message)
                self.assertIn(field, error_message)

    def test_batch_file_with_own_resources_is_accepted(self):
        own_file_id, own_vs_id = self._create_resources(self.token, "own")

        chat_resp = self._upload_batch_lines(self._chat_body_with_file(own_file_id))
        responses_resp = self._upload_batch_lines(
            self._responses_body(own_file_id, own_vs_id), url="/v1/responses"
        )

        self.assertEqual(chat_resp.status_code, 200, chat_resp.json())
        self.assertEqual(responses_resp.status_code, 200, responses_resp.json())

    def test_batch_file_with_denied_model_is_rejected_like_an_unknown_model(self):
        resource = Resource.objects.get(kind=ResourceKind.MODEL, name="dall-e-2")
        AccessRule.objects.create(
            resource=resource, effect=AccessEffect.DENY, org=Org.objects.get(name="E060")
        )
        batch_file = SimpleUploadedFile(
            "batch.jsonl",
            (
                b'{"custom_id":"good-1","method":"POST","url":"/v1/chat/completions",'
                b'"body":{"model":"main","messages":[{"role":"user","content":"hi"}]}}\n'
                b'{"custom_id":"denied-2","method":"POST","url":"/v1/images/generations",'
                b'"body":{"model":"image","prompt":"hi"}}\n'
            ),
            content_type="application/json",
        )

        resp = self.client.post(
            self.url_files, {"file": batch_file, "purpose": "batch"}, headers=self.headers
        )

        self.assertEqual(resp.status_code, 400, resp.json())
        self.assertIn(
            "Unknown model 'image' for custom_id 'denied-2'", resp.json()["error"]["message"]
        )
        self.assertFalse(FileObjectModel.objects.exists())


class TestCatchRouterExceptionsFiles(GatewayFilesTestCase):
    def test_file_post_bad_request_error(self):
        """Test files POST view catches Bad Request (400) from upstream."""
        bad_request = MockConfig(
            status_code=400,
            response_data={
                "error": {
                    "message": "Invalid file purpose",
                    "type": "invalid_request_error",
                    "param": "purpose",
                    "code": "invalid_value",
                }
            },
        )

        # Patch upstream files endpoint to return 400
        content = b"test content"
        f = SimpleUploadedFile("test.txt", content, content_type="text/plain")
        with self.mock_server.patch_external_api(self.url_files, bad_request):
            resp = self.client.post(
                self.url_files, {"file": f, "purpose": "assistants"}, headers=self.headers
            )

        self.assertEqual(resp.status_code, 400)
        self.assertIn("Invalid file purpose", resp.json()["error"]["message"])

    def test_file_get_bad_request_error(self):
        """Test file GET view catches Bad Request (400) from upstream."""
        # Create a file successfully first
        content = b"test content"
        f = SimpleUploadedFile("test.txt", content, content_type="text/plain")
        resp = self.client.post(
            self.url_files, {"file": f, "purpose": "assistants"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 200)
        file_id = resp.json()["id"]

        # Patch upstream file retrieval to return 400
        file_url = reverse("gateway:file", args=[file_id])
        bad_request = MockConfig(
            status_code=400,
            response_data={
                "error": {
                    "message": "Invalid file ID",
                    "type": "invalid_request_error",
                    "param": "file_id",
                    "code": "invalid_value",
                }
            },
        )

        with self.mock_server.patch_external_api(file_url, bad_request):
            resp = self.client.get(file_url, headers=self.headers)

        self.assertEqual(resp.status_code, 400)
        self.assertIn("Invalid file ID", resp.json()["error"]["message"])

    def test_file_content_get_bad_request_error(self):
        """Test file.content GET view catches Bad Request (400) from upstream."""
        # Create a file successfully first
        content = b"test content"
        f = SimpleUploadedFile("test.txt", content, content_type="text/plain")
        resp = self.client.post(
            self.url_files, {"file": f, "purpose": "assistants"}, headers=self.headers
        )
        self.assertEqual(resp.status_code, 200)
        file_id = resp.json()["id"]

        # Patch upstream file content retrieval to return 400
        content_url = reverse("gateway:file", args=[file_id])
        bad_request = MockConfig(
            status_code=400,
            response_data={
                "error": {
                    "message": "Cannot retrieve file content",
                    "type": "invalid_request_error",
                    "param": "file_id",
                    "code": "invalid_value",
                }
            },
        )

        with self.mock_server.patch_external_api(content_url, bad_request):
            resp = self.client.get(content_url, headers=self.headers)

        self.assertEqual(resp.status_code, 400)
        self.assertIn("Cannot retrieve file content", resp.json()["error"]["message"])


class TestExtractPreview(SimpleTestCase):
    def test_preview_is_capped_for_very_long_lines(self):
        """Long batch lines must not produce a preview larger than the cap."""
        content = "\n".join(["x" * 200_000] * 10).encode()

        preview = extract_preview(content)

        self.assertLessEqual(len(preview), 16 * 1024)

    def test_preview_total_is_capped_when_many_lines_requested(self):
        """Many long lines must hit the total cap, not just the per-line cap."""
        content = "\n".join(["x" * 2_000] * 100).encode()

        preview = extract_preview(content, num_lines=100)

        self.assertLessEqual(len(preview), 16 * 1024)
        self.assertTrue(preview.endswith("… [truncated]"))

    def test_num_lines_is_clamped(self):
        """A caller cannot request more lines than the preview maximum."""
        content = "\n".join(["y"] * 1_000).encode()

        preview = extract_preview(content, num_lines=1_000_000)

        self.assertLessEqual(preview.count("\n") + 1, 100)
