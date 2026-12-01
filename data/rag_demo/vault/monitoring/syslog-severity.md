---
id: monitoring-syslog-severity
title: "Syslog Severity Levels"
category: monitoring
tags:
  - syslog
  - severity
  - logging
source: "Original educational summary"
references:
  - "RFC 5424: Severity field"
reviewed: 2026-11-30
---

# Syslog Severity Levels

## Overview

Syslog severity ranges from 0 to 7. Lower numbers indicate greater urgency: emergency (0), alert (1), critical (2), error (3), warning (4), notice (5), informational (6), and debug (7).

## How it works

Severity is the sender assessment of message urgency, not a universal incident-impact score or proof of malicious activity. Facility and severity are distinct attributes in syslog priority.

## Operational use and limitations

Tune alerting around event meaning, source, and environment rather than paging on every high-severity message. A low-severity pattern may matter more than an isolated hardware alert.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.