from unittest.mock import patch

from django.contrib.auth import get_user_model

from gateway.config import get_router_config
from gateway.tests.utils import _build_chat_headers
from gateway.tests.utils.base import GatewayIntegrationTestCase
from management.models import (
    AccessEffect,
    AccessRule,
    Org,
    Request,
    Resource,
    ResourceKind,
    ServiceAccount,
    Team,
    Token,
    UserProfile,
)


def new_key(token: Token) -> str:
    """Give the token a new key and return it."""
    key = token._set_new_key()
    token.save()
    return key


class ListModelsIntegrationTest(GatewayIntegrationTestCase):
    def _send_model_list_request(self):
        return self.client.get("/models", content_type="application/json", headers=self.headers)

    def test_list_models(self):
        """
        Sends a request to list available models from the vLLM server using the Django test client.
        After the request, checks that the database contains one request and the endpoint matches.
        """
        response = self._send_model_list_request()

        self.assertEqual(
            response.status_code,
            200,
            f"Expected 200 OK, got {response.status_code}: {response.content}",
        )

        response_json = response.json()

        # OpenAI API returns an object with a 'data' attribute that is a list of models
        self.assertIn("data", response_json)
        self.assertIsInstance(response_json["data"], list)
        self.assertGreater(len(response_json["data"]), 0)

        # Check that at least one model matches the expected model name
        model_ids = [m["id"] for m in response_json["data"] if "id" in m]
        self.assertIn(self.model, model_ids)

        # Check that the database contains one request and endpoint matches
        requests = list(Request.objects.all())
        self.assertEqual(len(requests), 1, "There should be exactly one request after list models.")
        req = requests[0]
        self.assertIn("models", req.path, "Request endpoint should be for model listing.")

    def test_model_group_info_exposes_context_window(self):
        """The LiteLLM /model_group/info endpoint exposes token limits, so
        LiteLLM-aware clients read the context window from the gateway."""

        config = {
            "model_list": [
                {
                    "model_name": self.model,
                    "litellm_params": {"model": f"openai/{self.model}"},
                    "model_info": {
                        "id": self.model,
                        "max_tokens": 262144,
                        "max_output_tokens": 32768,
                        "supports_vision": True,
                    },
                },
                {
                    "model_name": "explicit-model",
                    "litellm_params": {"model": "openai/explicit-model"},
                    "model_info": {
                        "id": "explicit-model",
                        "max_input_tokens": 999999,
                        "max_tokens": 262144,
                    },
                },
                {
                    "model_name": "no-info-model",
                    "litellm_params": {"model": "openai/no-info-model"},
                    "model_info": {"id": "no-info-model"},
                },
            ]
        }
        for name in ("explicit-model", "no-info-model"):
            Resource.objects.create(
                kind=ResourceKind.MODEL, config_id=name, name=name, approved=True
            )
        with patch("gateway.config.get_router_config", return_value=config):
            response = self.client.get(
                "/model_group/info", content_type="application/json", headers=self.headers
            )

        self.assertEqual(response.status_code, 200)
        entries = {entry["model_group"]: entry for entry in response.json()}
        info = entries[self.model]["model_info"]
        # max_input_tokens is derived from max_tokens (the context length)
        self.assertEqual(info["max_input_tokens"], 262144)
        self.assertEqual(info["max_output_tokens"], 32768)
        self.assertTrue(info["supports_vision"])
        # An explicit max_input_tokens in the config is never overwritten
        self.assertEqual(entries["explicit-model"]["model_info"]["max_input_tokens"], 999999)
        # Models without token limits get no token fields at all
        self.assertNotIn("max_input_tokens", entries["no-info-model"]["model_info"])

    def test_list_models_with_invalid_token(self):
        """
        Sends a request to list available models from the vLLM server with an invalid API key.
        Expects an authentication error (401 or 403).
        """
        # Prepare headers with an invalid token
        headers = {
            "HTTP_AUTHORIZATION": "Bearer invalid-token-123",
            "CONTENT_TYPE": "application/json",
        }

        # No payload needed for model listing
        response = self.client.get("/models", content_type="application/json", headers=headers)

        # Should be 401 Unauthorized or 403 Forbidden
        self.assertIn(
            response.status_code,
            [401, 403],
            f"Expected 401 or 403 for invalid token, "
            f"got {response.status_code}: {response.content}",
        )

        # There should be no request recorded in the database
        # (or possibly one, depending on implementation)
        requests = list(Request.objects.all())
        self.assertEqual(len(requests), 0, "There should be no request recorded for invalid token.")

    def test_lists_show_only_models_available_to_the_token(self):
        org = Org.objects.get(name="E060")
        nano = Resource.objects.get(kind=ResourceKind.MODEL, name=self.model)
        AccessRule.objects.create(resource=nano, effect=AccessEffect.DENY, org=org)
        Resource.objects.filter(kind=ResourceKind.MODEL, name="dall-e-2").update(approved=False)
        Resource.objects.filter(kind=ResourceKind.MODEL, name="whisper-1").update(in_config=False)
        configured = {m["model_name"] for m in get_router_config()["model_list"]}
        expected = configured - {self.model, "dall-e-2", "whisper-1"}

        response = self._send_model_list_request()
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual({m["id"] for m in response.json()["data"]}, expected)

        response = self.client.get("/model_group/info", headers=self.headers)
        self.assertEqual(response.status_code, 200, response.content)
        self.assertEqual({entry["model_group"] for entry in response.json()}, expected)

    def test_org_deny_with_team_allow_lists_the_model_for_the_teams_service_keys_only(self):
        """d1-3B is denied for org E060 and allowed for its team Whale. Team rules cover
        only the team's service-account keys: Whale's members still lose the model on
        their personal keys, which check token -> user -> org."""
        model = "LiquidAI/d1-3B"
        e060, whale = Org.objects.get(name="E060"), Team.objects.get(name="Whale")
        d1 = Resource.objects.get(kind=ResourceKind.MODEL, config_id=model)
        AccessRule.objects.create(resource=d1, effect=AccessEffect.DENY, org=e060)
        AccessRule.objects.create(resource=d1, effect=AccessEffect.ALLOW, team=whale)

        me = get_user_model().objects.get(username="Me")
        dolphin = ServiceAccount.objects.create(
            name="dolphin-bot", team=Team.objects.create(name="Dolphin", org=e060)
        )
        marie = get_user_model().objects.create_user("Marie", "marie@example.com")
        UserProfile.objects.create(user=marie, org=Org.objects.create(name="Physics"))
        keys = {
            "Me's personal key (member of Whale)": (self.AQUEDUCT_ACCESS_TOKEN, False),
            "Whale's service-account key": (
                new_key(Token.objects.get(service_account__team=whale)),
                True,
            ),
            "Dolphin's service-account key (other team, same org)": (
                new_key(Token(name="dolphin", user=me, service_account=dolphin)),
                False,
            ),
            "Marie's personal key (other org)": (new_key(Token(name="marie", user=marie)), True),
        }

        for label, (key, listed) in keys.items():
            with self.subTest(label):
                response = self.client.get("/models", headers=_build_chat_headers(key))
                self.assertEqual(response.status_code, 200, response.content)
                self.assertEqual(model in {m["id"] for m in response.json()["data"]}, listed)
