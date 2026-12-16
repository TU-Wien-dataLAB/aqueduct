from django.contrib.auth.mixins import LoginRequiredMixin
from django.views.generic import TemplateView

from management.models import ResourceKind
from management.resource_access import available_mcp_servers, awaiting_approval


class MCPServersView(LoginRequiredMixin, TemplateView):
    """
    Displays the configured MCP servers available to the user. Superusers are also told
    which servers await approval.
    """

    template_name = "management/mcp_servers.html"

    def get_context_data(self, **kwargs) -> dict[str, object]:
        context = super().get_context_data(**kwargs)
        try:
            context["mcp_servers"] = available_mcp_servers(self.request.user)
            # Add the current site's domain for constructing full URLs
            context["site_host"] = f"{self.request.scheme}://{self.request.get_host()}"
        except RuntimeError as e:
            context["mcp_servers"] = {}
            context["error"] = str(e)
        context["awaiting_approval"] = awaiting_approval(self.request.user, ResourceKind.MCP_SERVER)

        return context
