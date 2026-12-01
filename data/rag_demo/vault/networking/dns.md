---
id: networking-dns
title: "Domain Name System"
category: networking
tags:
  - dns
  - names
  - records
source: "Original educational summary"
references:
  - "RFC 1034"
  - "RFC 1035"
reviewed: 2026-11-30
---

# Domain Name System

## Overview

DNS is a distributed naming system that lets clients discover data associated with domain names. Common lookups request A or AAAA address records; DNS also carries mail routing, service, and verification data.

## How it works

A stub resolver asks a recursive resolver, which may answer from cache or follow referrals. Caches honor time-to-live values. DNS commonly uses UDP and also supports TCP. DNSSEC authenticates data in supported paths but does not encrypt queries.

## Operational use and limitations

If a name fails while its IP responds, inspect resolver settings, records, and cache state. A successful lookup does not prove a server is safe or that the application connection is encrypted.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.