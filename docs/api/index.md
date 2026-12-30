---
title: API Reference
nav_order: 5
---

# API Reference

The API Reference provides detailed information on the HTTP endpoints exposed by the Aqueduct AI Gateway.
Nearly all endpoints are fully compatible with the OpenAI API, so you can use existing OpenAI clients (such as the OpenAI Python SDK)
or plain HTTP clients (e.g., `curl`) to make requests. The one exception is [`/systemone`](systemone.md), which proxies a
vLLM-specific structured-decisions API that is **not** part of the OpenAI API (see the [design decisions](../systemone-design.md)).

## Available Endpoints

| Endpoint                     | Method      | Description                             |
|------------------------------|-------------|-----------------------------------------|
| `/completions`               | POST        | Text completions                        |
| `/chat/completions`          | POST        | Chat-based completions                  |
| `/rerank`                    | POST        | Rerank documents by relevance           |
| `/embeddings`                | POST        | Text embeddings                         |
| `/models`                    | GET         | List available models                   |
| `/files`                     | GET, POST   | Manage input files for batch processing |
| `/files/{file_id}`           | GET, DELETE | Retrieve or delete a specific file      |
| `/files/{file_id}/content`   | GET         | Download file contents                  |
| `/batches`                   | GET, POST   | List or create batch jobs               |
| `/batches/{batch_id}`        | GET         | Retrieve batch status and metadata      |
| `/batches/{batch_id}/cancel` | POST        | Cancel a batch job                      |
| `/audio/speech`              | POST        | Generate audio from text                |
| `/images/generations`        | POST        | Generate images from text               |
| `/images/edits`              | POST        | Edit images from a text prompt          |
| `/decisions`                 | POST        | Evaluate structured classification and scoring questions |
| `/vector_stores`             | GET, POST   | Create and list vector stores           |
| `/vector_stores/{id}`        | GET, POST, DELETE | Manage vector stores                    |
| `/vector_stores/{id}/search` | POST        | Search vector stores                    |
| `/vector_stores/{id}/files`  | GET, POST   | Add and list files in vector stores     |
| `/vector_stores/{id}/files/{file_id}` | GET, POST, DELETE | Manage files in vector stores         |
| `/vector_stores/{id}/files/{file_id}/content` | GET | Download file content               |
| `/vector_stores/{id}/file_batches`  | POST        | Create file batches                    |
| `/vector_stores/{id}/file_batches/{batch_id}` | GET, POST | Retrieve or cancel batches      |
| `/vector_stores/{id}/file_batches/{batch_id}/files` | GET | List files in batch            |
| `/systemone`                | POST        | Structured decisions (vLLM-specific, not OpenAI-compatible) |
| `/mcp-servers/{name}/mcp`    | GET, POST, DELETE | Model Context Protocol server interaction |

Click an endpoint below to learn more:

- [Completions](completions.md)
- [Chat Completions](chat-completions.md)
- [Embeddings](embeddings.md)
- [Rerank](rerank.md)
- [List Models](models.md)
- [Files](files.md)
- [Batches](batches.md)
- [Vector Stores](vector-stores.md)
- [Audio Speech](speech.md)
- [Image generation](image_generation.md)
- [Image Edit](image-edit.md)
- [Decisions](decisions.md)
- [Model Context Protocol (MCP)](mcp.md)
- [SystemOne](systemone.md)

---


## Sending `user_id` in API requests

If you make a request to Aqueduct via the API, you can send the additional `user_id` parameter
in the body of the chat completion/embedding/... request to tell Aqueduct that the request
was made by a specific user using your token. An example chat completion request body could
look like this:

```json
{
      "model": "your-model-name",
      "messages": [
          {"role": "system", "content": "You are a helpful assistant."},
          {"role": "user", "content": "Write me a short poem!"}
      ],
      "user_id": "janedoe@example.com"
  }
```
Note that user ID can be anything: an email address, a UUID, a username, etc. Aqueduct does not validate
whether a user with that ID exists.

Why is this useful?

You can check the usage of your token per individual user if you manage a service that calls Aqueduct.
For this, go to the [Usage page](../user-guide/usage.md#request-counts-by-token--organization--user-id),
click on your token in the list, and you will see the requests grouped by the value of `user_id`
sent with the request.

If the `user_id` of a request matches the email address of your user in Aqueduct,
you see it in your Usage page, just as if you owned the token.


## Troubleshooting

Here are some common errors and how to resolve them:

- **401 Unauthorized**
  - **Cause:** Invalid or missing API token.
  - **Solution:** Ensure you are using a valid Aqueduct token in the `Authorization` header.

- **404 Not Found**
  - **Cause:** Incorrect endpoint URL or model name.
  - **Solution:** Double-check the endpoint URL and model name. Use the `/models` endpoint to list available models.

- **429 Too Many Requests**
  - **Cause:** A rate limit was reached. The error's `code` says whose limit it is:
    - `key_rate_limit_exceeded`: your API key's own requests or tokens per minute, hour or day.
    - `key_concurrency_limit_exceeded`: your API key's own limit on requests in progress at once.
    - `model_rate_limit_exceeded`: the model's requests per minute, shared by all users.
    - `model_concurrency_limit_exceeded`: the model's requests in progress, shared by all users.
  - **Solution:** Wait for the time in the `Retry-After` header before retrying. Shared (`model_…`) limits count all users' traffic together, so they can apply even when your own usage is low. To raise your own (`key_…`) limits, contact your administrator.

- **503 Service Unavailable**
  - **Cause:** With the `code` `concurrency_limits_unavailable`, the gateway cannot reach the Redis that tracks requests in progress.
  - **Solution:** Retry later. If it persists, contact your administrator.

- **Other Errors**
  - Check your request payload for correct formatting.
  - Ensure your Aqueduct endpoint is reachable and you have network access.

If you continue to experience issues, consult the Aqueduct documentation or contact support.
