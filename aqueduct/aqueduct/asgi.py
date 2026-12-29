"""
ASGI config for management project.

It exposes the ASGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/5.2/howto/deployment/asgi/
"""

import os

from django.core.asgi import get_asgi_application

from gateway.config import get_tokenizer

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "aqueduct.settings")

application = get_asgi_application()

# Fail at startup instead of trying to download the tokenizer during a request.
get_tokenizer()
