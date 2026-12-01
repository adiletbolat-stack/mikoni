---
id: networking-routing
title: "IP Routing Fundamentals"
category: networking
tags:
  - routing
  - gateway
  - ip
source: "Original educational summary"
references:
  - "RFC 1812"
reviewed: 2026-11-30
---

# IP Routing Fundamentals

## Overview

Routing selects a next hop for an IP packet based on its destination and route information. A host usually sends off-subnet traffic to a default gateway.

## How it works

Static routes are entered directly; dynamic protocols exchange reachability. Longest-prefix matching chooses the most specific route. Misconfiguration can create loops, black holes, or asymmetric paths.

## Operational use and limitations

Compare host and router tables and verify forward and return paths. A selected next hop does not prove firewall permission or remote service availability.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.