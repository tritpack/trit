# reporting a security issue

use private vulnerability reporting in the repo's security tab if it's
available. otherwise open an issue asking for a private contact.

keep the details out of the public issue.

in the private report, include the revision, os, command and the smallest
example that reproduces the problem. leave out sensitive data.

## checking archives

`trit -t file.trit` checks the entire archive. checksums can catch
corruption. they can't tell you who sent the file.

when extracting to a path, trit verifies the archive before putting the
file in place. a pipe can receive data before a later check fails.

for untrusted input, use a separate working directory and set resource limits
through the os.

`--memory-limit` controls how many workers trit starts. it can't cap the
memory used by the whole process.
