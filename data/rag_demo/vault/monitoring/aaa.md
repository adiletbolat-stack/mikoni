---
id: monitoring-aaa
title: "AAA: Authentication, Authorization, Accounting"
category: monitoring
tags:
  - aaa
  - authentication
  - authorization
  - accounting
source: "Original educational summary"
references:
  - "RFC 2865: RADIUS"
  - "RFC 8907: TACACS+"
reviewed: 2026-11-30
---

# AAA: Authentication, Authorization, Accounting

## Overview

AAA is a framework for controlling and recording access. Authentication asks who a user or device is; authorization defines permitted actions; accounting records activity for audit or operations.

## How it works

Central services apply consistent policy across network devices. RADIUS and TACACS+ are protocols often used for network access control. Availability matters because unreachable authentication can interrupt administration.

## Operational use and limitations

Use unique accounts, least privilege, protected management paths, and audited emergency access. Review accounting logs for anomalous privilege use; a record does not prove activity was legitimate.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.