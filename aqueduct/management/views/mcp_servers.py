from django.contrib.auth.mixins import LoginRequiredMixin
from django.views.generic import TemplateView

from gateway import config
from management.models import ResourceKind
from management.resource_access import available_mcp_servers, awaiting_approval


class MCPServersView(LoginRequiredMixin, TemplateView):
    """
    Displays the configured MCP servers available to the user. Users who may approve
    MCP servers also see those awaiting approval.
    """

    template_name = "management/mcp_servers.html"

    def get_context_data(self, **kwargs) -> dict[str, object]:
        context = super().get_context_data(**kwargs)
        try:
            available = available_mcp_servers(self.request.user)
            pending = awaiting_approval(self.request.user, ResourceKind.MCP_SERVER)
            context["mcp_servers"] = {
                name: {**server, "approval_url": pending.get(server["id"])}
                for name, server in config.get_mcp_config().items()
                if name in available or server["id"] in pending
            }
            # Add the current site's domain for constructing full URLs
            context["site_host"] = f"{self.request.scheme}://{self.request.get_host()}"
        except RuntimeError as e:
            context["mcp_servers"] = {}
            context["error"] = str(e)

        return context
