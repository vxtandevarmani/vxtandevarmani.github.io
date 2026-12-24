+++
title = "the house style"
date = 2026-10-20
description = "how a letter here is put together: headings, notes, code, quotes and the rest."
[taxonomies]
tags = ["meta"]
[extra]
toc = true
+++

every letter is a markdown file in `content/posts/`. this one shows each piece the paper knows how to print, so it doubles as a cheat sheet: copy what you need.

## the envelope

the top of each file says what the letter is and when it was sent:

```toml
+++
title = "my letter"
date = 2026-10-20
description = "one line, shown under the title and in the index"
[taxonomies]
tags = ["pwn"]
[extra]
toc = true      # adds the "in this letter" list
art = "vase"    # a plate at the head of the letter (see "pictures")
+++
```

the date becomes the postmark and the dateline. tags become subjects, and every subject gets its own feed.

## headings and text

`## a heading` becomes a red rule with the heading set into it, the way a zine marks its sections. `### a smaller one` gets a gold marker:

### like this

everything is set in unifont, a pixel font with a glyph for nearly every character there is. it has no bold and no italic, so **bold** turns red and *italic* gets underscores, the way a plain-text email would do it. [links](https://www.getzola.org) are red and underlined. quotes and dashes curl themselves ("like this" -- and like this) because the site uses smart punctuation.

> a quotation hangs off a rule, the way one letter quotes another.

lists:

- a tilde for each item
- short lines read best

1. numbered lists get red numerals
2. like a ledger

## notes

three kinds, written as shortcodes:

```
{%/* note(kind="info") */%}an aside{%/* end */%}
{%/* note(kind="warn") */%}something that will bite{%/* end */%}
{%/* note(kind="pwn") */%}the good part{%/* end */%}
```

{% note(kind="info") %}
an aside, for context the reader can skip.
{% end %}

{% note(kind="warn") %}
something that will bite you if you skip it.
{% end %}

{% note(kind="pwn") %}
the good part. `eip = 0x41414141`
{% end %}

## code

fenced blocks are typed in a box, with the language in the corner:

```c
// classic
char buf[64];
gets(buf);
```

```python
from pwn import *

p = remote("10.10.14.7", 1337)
p.sendline(b"A" * 72 + p64(0xdeadbeef))
p.interactive()
```

## pictures

the pictures are ANSI art, drawn by a program (`tools/plates.py`), each one engraved too. any of them can head a letter: name it under `[extra]` in the envelope, as `art = "clockwork"`. or set one in the middle of a letter, with a caption:

```
{{/* ansi(src="ans/tourbillon.ans", max=2, caption="a tourbillon") */}}
```

{{ ansi(src="ans/tourbillon.ans", max=2, caption="a tourbillon, at half size") }}

`max` is the size of a character cell in pixels: 4 fills the page with a plate's 160 columns, 2 is half that. ANSI can be written straight into the letter too, escapes and all, as `\e[` or `^[[`:

```
{%/* ansi(cols=34) */%}
\e[1;31m ▄█▄ ▄█▄  \e[0;33mgreetings from
\e[1;31m ▀█████▀  \e[0;36mthe bbs years
\e[1;31m   ▀█▀\e[0m
{%/* end */%}
```

{% ansi(cols=34) %}
\e[1;31m ▄█▄ ▄█▄  \e[0;33mgreetings from
\e[1;31m ▀█████▀  \e[0;36mthe bbs years
\e[1;31m   ▀█▀\e[0m
{% end %}

new plates are drawn by `tools/plates.py`; the [readme](https://github.com/vxtandevarmani/vxtandevarmani.github.io#plates) says how.

## tables and footnotes

| piece                 | set in               |
|-----------------------|----------------------|
| the name              | spencer pixel        |
| titles, the signature | roundhand pixel      |
| everything else       | unifont              |
| the pictures          | sixteen colours of ANSI |

footnotes collect at the foot of the letter.[^1]

[^1]: like this one.

---

that's the whole kit. three dashes on a line of their own print the ornament above.
