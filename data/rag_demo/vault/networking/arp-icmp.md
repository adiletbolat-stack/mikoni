---
id: networking-arp-icmp
title: "ARP and ICMP Diagnostics"
category: networking
tags:
  - arp
  - icmp
  - diagnostics
source: "Original educational summary"
references:
  - "RFC 826: ARP"
  - "RFC 792: ICMP"
reviewed: 2026-11-30
---

# ARP and ICMP Diagnostics

## Overview

ARP resolves an IPv4 address on a local link to a hardware address. ICMP carries network-layer control and diagnostic messages, including echo requests used by ping.

## How it works

ARP is limited to a local broadcast domain; IPv6 uses Neighbor Discovery. ICMP can report unreachable destinations or expired hop limits. Networks may filter echo while still forwarding application traffic.

## Operational use and limitations

Inspect neighbor caches for same-subnet failures. Traceroute responses can be suppressed. Unexpected address-to-hardware mappings can indicate duplicate addressing or spoofing.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.