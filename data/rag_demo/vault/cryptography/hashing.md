---
id: cryptography-hashing
title: "Cryptographic Hash Functions"
category: cryptography
tags:
  - hashing
  - integrity
  - password-storage
source: "Original educational summary"
references:
  - "NIST FIPS 180-4"
  - "NIST SP 800-132"
reviewed: 2026-11-30
---

# Cryptographic Hash Functions

## Overview

A cryptographic hash maps input data to a fixed-length digest. Secure hashes are designed to make preimages and collisions computationally difficult; hashing is one-way and is not encryption.

## How it works

A digest can detect accidental or malicious changes when compared with a trusted value. Password storage requires a dedicated salted password-hashing scheme such as Argon2id, scrypt, or an approved PBKDF, not a fast general-purpose hash alone.

## Operational use and limitations

Choose a current algorithm for the intended use and protect the reference digest. For passwords use unique salts and suitable work factors; never describe a hash as decryptable.

## Source note

This is an original concise teaching summary, not a quotation or an official interpretation. Listed standards are reference pointers for further reading.