---
id: networking-http-https
title: "HTTP and HTTPS"
category: networking
tags:
  - http
  - https
  - web
  - tls
source: "Original educational summary"
references:
  - "RFC 9110: HTTP Semantics"
  - "RFC 8446: TLS 1.3"
reviewed: 2026-11-30
---

# HTTP and HTTPS

## Overview

HTTP defines web request and response semantics. HTTPS is HTTP protected by TLS, which can provide confidentiality, integrity, and server authentication when certificate validation succeeds.

## How it works

Status codes describe response categories; headers and content carry further data. HTTPS protects a channel to an authenticated domain but does not make a site trustworthy or prevent phishing.

## Operational use and limitations

Avoid sending credentials over plaintext HTTP and validate certificates. A padlock indicates a protected connection to a name, not that page content is benign.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.