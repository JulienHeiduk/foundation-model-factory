# API Reference

## Authentication

Create a token under Settings, then API. Send it in the `X-Kestrel-Token` header. A token is shown only once and expires after 180 days unless you choose a shorter life.

## Rate limits

Each token may make 120 requests per minute. Beyond that the server answers with status 429 and a `Retry-After` header given in seconds.

## Listing computers

`GET /v2/computers` returns the computers paired with the server, 50 per page. Pass the `cursor` value from one response to the next request to get the following page.

## Starting a backup

`POST /v2/computers/{id}/backups` starts a backup immediately. If one is already running, the server answers with status 409 and the identifier of the current run.

## Webhooks

Webhooks call your own address when a backup finishes, a backup fails, or a drive needs attention. Each call is signed with HMAC-SHA256. If your address does not answer within eight seconds, the call is retried up to six times over 24 hours.

## Version 1

Version 1 of the API was switched off on 1 March 2026. Requests to `/v1` now receive status 410.
