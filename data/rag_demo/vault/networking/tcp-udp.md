---
id: networking-tcp-udp
title: "TCP and UDP Transport"
category: networking
tags:
  - tcp
  - udp
  - transport
source: "Original educational summary"
references:
  - "RFC 9293: TCP"
  - "RFC 768: UDP"
reviewed: 2026-11-30
---

# TCP and UDP Transport

## Overview

TCP and UDP are transport protocols carried over IP. TCP provides an ordered byte stream with retransmission and flow control. UDP sends independent datagrams without built-in delivery or ordering guarantees.

## How it works

Applications choose transport behavior for their requirements. TCP reliability does not provide confidentiality; TLS or another layer is needed. UDP applications handle loss and reordering when those properties matter.

## Operational use and limitations

A firewall permitting a TCP port does not imply matching UDP is reachable. Identify the transport in packet captures; UDP is not automatically faster for every workload.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.