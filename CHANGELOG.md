# Changelog

## Unreleased

### Changed

- Rate limits are now checked before concurrency limits. In every endpoint with limit checks,
  the order is: access token rate limits, model RPM, access token concurrency, model concurrency.
  A request over a rate limit is rejected before it takes a concurrency slot. As a result, a
  request rejected for concurrency now uses up rate-limit budget (requests per minute, hour and
  day, and the model's RPM budget).
