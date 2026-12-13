# Northwind Labs Password and Authentication Standard (synthetic example)

## Password length
Passwords for standard accounts must be at least 14 characters. Passphrases are encouraged. Passwords are checked against a list of breached and commonly used passwords when they are set.

## Expiration
Passwords do not expire on a schedule. They must be changed immediately if there is any sign they were exposed, for example in a phishing incident or a breach notification.

## Lockout
An account is locked for 15 minutes after 5 consecutive failed sign-in attempts.

## Multi-factor authentication
MFA is required for all remote access, email, and every cloud application that supports it. SMS codes are allowed only for standard accounts while an authenticator app is being set up.

## Service accounts
Service accounts use group managed service accounts where the application supports them; otherwise a random password of at least 30 characters stored in the password vault and rotated yearly.
