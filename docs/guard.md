# The guard: check coding agents and MCP tools before they act

An agent that has to ask for permission can forget to ask. The guard asks for it. It sits where
the tools are started, on the computer where the agent runs:

- **Claude Code:** before every tool call, such as a command, a file, a web page or an MCP tool,
  also inside subagents.
- **Any MCP client** that starts its servers as local programs, such as Claude Desktop, Cursor or
  VS Code: before every use of a server you put behind it.

Each action is checked against your rules. The answer is yes, no, or "a person has to approve
this first". Every answer of the gateway goes into the [signed record](government-readiness.md).
**If the check cannot run, the answer is no.** That no comes from the computer itself, so the agent
sees it but the record does not: for example when the gateway cannot be reached, or when the guard
cannot tell what an action would touch.

Experimental, December 2026. A check takes about 0.8 seconds on our Windows computer, 1.3 at worst, with
the gateway on the same machine.

## Set it up

You need a gateway: our hosted one with the Pro plan, or [your own](../trusthub-gateway), which is
free. In the console, make an identity and a key **for an agent**. That key can
only ask. It cannot approve, change rules or release a stopped agent.

```bash
pip install -e "./trusthub-sdk"     # from this repository
trusthub guard setup --url https://your-gateway --agent did:trusthub:acme:ana-laptop
```

It asks for the key and keeps it in `~/.trusthub/guard.json`, which only you can open, also on
Windows. If you ran `setup` on Windows before December 15, 2026, run it again: until then, other
accounts on the computer could read the file.

### Claude Code

```bash
trusthub guard claude-code            # for yourself
trusthub guard claude-code --managed  # for an administrator
```

This prints settings and changes nothing. Add the first to `~/.claude/settings.json`. The second
goes into the managed settings file it names, where users and projects cannot switch it off. It
also turns off other hooks and the mode that skips permission prompts, so read it first. Needs
Claude Code 2.1.295 or newer: older versions can go on when the guard itself fails.

A yes from Trust Hub does not skip Claude Code's own questions.

### MCP servers

Put the guard in front of the command that starts the server:

```json
{"command": "trusthub",
 "args": ["guard", "mcp", "--name", "notes", "--", "npx", "your-notes-server"]}
```

It also remembers how each tool described itself at first sight. If a server changes a description
later, which is a known attack, that tool is taken away until you run `trusthub guard accept notes`.
This memory is signed with the agent's key. The gateway keeps its own: if the memory on the computer
is deleted, the agent may read the new description, but it cannot use the tool before a person has
seen the description and approved it. A tool that is new is not reported by itself. Your rules decide
whether it can be used, so allow tools by name, not `mcp:notes/*`.

**If you used the guard before this memory was signed,** or gave the computer a new key, it has no valid
signature and the server's tools are refused. Look at the tools, then run `trusthub guard accept NAME`
once for each server.

In Claude Code the settings above are enough to check each use. They do not show the guard what a
tool says about itself, so they cannot notice a changed description. For servers you do not fully
trust, use both. An action that needs a person then needs two approvals.

## Write rules

| The agent wants to | Action | Resource |
|---|---|---|
| Run a plain command | `run` | `shell:git status` |
| Run anything with quotes, pipes, variables, several commands | `run` | `shell:(complex)` |
| Read, write or search files | `read`, `write`, `search` | `file:C:/work/app/main.py`, where it really is, after links. A search names its folder, and can show what is in every file there |
| Open a web page | `fetch` | `https://example.com/page` |
| Use an MCP tool | `call` | `mcp:github/create_issue` |
| Read from an MCP server | `read` | `mcp:notes/resource/...` |
| Anything else | `use` | `tool:Agent` |

**Name what is allowed, not what is forbidden.** Nobody can list every command that deletes a file.
A good start: allow reading in the project folder, allow the few plain commands you use, ask a
person for `shell:(complex)` and for writing outside the project. Allow `shell:git status`, not
`shell:git *`: many programs can start others.

**Without any rule, everything is allowed** and recorded, which shows you what your agents do.
After the first rule, everything that no rule allows is refused.

A rule that refuses or asks can also wait for a reason. In the console, or with the API:

- **After so many times:** "ask a person after 20 reads of `file:*/customers/*` in 60 minutes".
  Counted for each agent, from when the rule is saved, in whole minutes. At most 50 such rules.
- **After outside text:** only once the agent has read something that a stranger could have written.
  Your own software has to say so, in the field `outside` of its check. The guard does not say it yet,
  so for the guard such a rule always applies.

An approval is for one exact action in one folder, once. `--wait 120` waits two minutes for a
person. Without it, the agent is told to try again after the approval.

## The guard's own settings

Whoever can change the settings of an agent can switch off its guard, or leave a command that runs
when someone starts Claude Code. Attackers did the second in 2026, according to
[Google](https://cloud.google.com/blog/topics/threat-intelligence/agentic-threat-activity-crosses-a-significant-threshold)
and [Mend](https://www.mend.io/blog/shai-hulud-sap-cap-supply-chain-attack-claude-code/). So:

**An agent needs a person for it,** whatever your rules say:

- to write anything in `.claude` that decides what runs, `.mcp.json`, and the same files of Cursor,
  VS Code, Codex, Windsurf and Gemini CLI,
- to write the guard's own program, or the Python it runs in,
- to read or write the guard's key, also with a search above its folder,
- to run a command, or use an MCP tool, that names one of these, such as `claude mcp add`.

`trusthub guard setup --no-protect-settings` turns this off.

**You hear about it when somebody else does it,** if you let the computer report:

```bash
trusthub guard status                      # what would be reported, and nothing is sent
trusthub guard status --report --every 5   # run this every 5 minutes, with cron or Task Scheduler
```

The first report is taken as right, so look at it once. After that, the console lists every change
under Approvals, "Guarded computers", until a person agrees: a guard that is gone or has other
settings, a new program that starts by itself, a new or changed MCP server, other permissions. So is
a computer that misses three reports, or says it will report less often. If you run `--report` by
hand, leave `--every` out: then the plan stays as it was.
Both go into the signed record, where your security system can pick them up. The gateway does not
send e-mails or messages itself.

A report holds the names of programs, servers and files, and a code for each setting. It never holds
commands, addresses or keys.

## Stop an agent

Put it in quarantine in the console. Its next action is refused and its Claude Code session ends.
An answer it is still writing, or a command that already runs, is not interrupted.

## Find agents without a guard

```bash
trusthub guard find
```

Lists the agents and MCP servers in the settings of Claude Code, Claude Desktop, Cursor, VS Code,
Windsurf, Codex and Gemini CLI. Reads files on your computer, prints names only, sends nothing. It
does not see other programs, or agents that run without such settings.

## Send the record to your security system

Make a key "for a security system" in the console. It can only read the record.

```bash
trusthub forward /var/log/trusthub.jsonl --url https://your-gateway --key-file key.txt --every 30
```

Each line is an [OCSF](https://schema.ocsf.io) 1.3 event that a log collector can pick up. The
format passed OCSF's own checker. We have not tried it with a particular product yet.

## What leaves the computer

The names above, the folder, and what the action would do, at most 4,000 characters, for the person
who approves. This includes parts of commands and of files that the agent writes. Private values
that Trust Vault recognizes are hidden first, but **it does not recognize all of them**. With
`setup --no-share-details` only names are sent, and an approver sees less.

## What it does not do

- **It is not a sandbox.** It checks the words of a command, not what the program then does. If you
  allow `python build.py`, whatever is in that file runs. An agent that may run anything can also
  change the guard's settings. Use managed settings, and an account without administrator rights.
- **A command can hide what it touches.** A program that the agent wrote can change a settings file
  without naming it in the command. The next report shows the change, after it happened.
- **Reports can be faked** by someone who has the agent's key, which is on the same computer. They
  show what honest software and most malware change, not what a careful thief of keys hides.
- **In commands it reads words.** It knows the usual ways to name a settings file, not all of them.
- **`CLAUDE.md` and other instructions in plain text are not protected.** They change what an agent
  wants, not what it may do.
- **Another hook or a variable can interfere.** Without `--managed`, a project you trust can add a
  hook that changes an action after it was checked. On Linux and macOS a project can also set
  variables that load a program into every other one, such as `LD_PRELOAD`. So only trust projects
  you would run code from.
- Between the answer and the action, a file or link can still be exchanged by another program.
- Files on other computers, such as `\\server\share`, are refused.
- Refusals that happen on the computer, before the gateway is asked, are not in the record.
- The guard itself does not run in the FIPS validated module.
- It sees only Claude Code and the MCP servers behind it. The built-in tools of Cursor, Codex and
  others, and MCP servers reached over the web, are not checked.
- Commands that a person types, also with `!` in Claude Code, are outside it as far as we know.
- It does not recognize hidden instructions in a text. It limits what they can lead to.
- It does not see viruses, other programs or the network. It does not replace endpoint protection
  such as CrowdStrike Falcon or Microsoft Defender. Run it next to that.
- No one from outside has tested it. A second AI reviewer, not involved in building it, found 19
  weaknesses before the first release. They are fixed or listed here.

## How we tested it

With Claude Code 2.1.326 on Windows, in its normal permission mode: a refused `rm` left the file in
place, also in a subagent. The same when the guard was missing, crashed, took too long, or could not
reach the gateway. A stopped agent's session ended. Claude Code's own MCP server ran behind the
guard. [More than 150 automatic tests](../trusthub-sdk/tests/unit/guard) try to get around it, with
two-faced messages, disguised commands and changed tools.

Not tested yet: macOS and Linux with a real Claude Code, the managed settings file, and the mode
that skips permission prompts.
