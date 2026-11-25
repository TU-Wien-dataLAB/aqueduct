from django.contrib.auth.mixins import LoginRequiredMixin
from django.views.generic import TemplateView

from management.resource_access import available_mcp_servers


class MCPServersView(LoginRequiredMixin, TemplateView):
    """
    Displays the configured MCP servers available to the user.
    """

    template_name = "management/mcp_servers.html"

    def get_context_data(self, **kwargs) -> dict[str, object]:
        context = super().get_context_data(**kwargs)
        try:
            mcp_config = available_mcp_servers(self.request.user)
            # Add default icon_url fallback for servers that don't have it
            for server_config in mcp_config.values():
                if "icon_url" not in server_config:
                    server_config["icon_url"] = "/static/icons/mcp.svg"
            context["mcp_servers"] = mcp_config
            # Add the current site's domain for constructing full URLs
            context["site_host"] = f"{self.request.scheme}://{self.request.get_host()}"
        except RuntimeError as e:
            context["mcp_servers"] = {}
            context["error"] = str(e)

        return context
