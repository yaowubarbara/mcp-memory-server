#!/usr/bin/env python3
"""Interactive demo showing memory decay and consolidation lifecycle."""

import sys
import time
from datetime import datetime, timedelta, timezone

# ── pretty print helpers ──

CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"
MAGENTA = "\033[35m"


def header(text):
    print(f"\n{BOLD}{CYAN}{'─' * 60}")
    print(f"  {text}")
    print(f"{'─' * 60}{RESET}\n")


def step(n, text):
    print(f"{BOLD}{MAGENTA}[Step {n}]{RESET} {BOLD}{text}{RESET}")
    print()


def show_memories(memories, config, now):
    from mcp_memory_server.decay import compute_activation

    mems = sorted(memories.values(),
                  key=lambda m: compute_activation(m, config, now), reverse=True)
    print(f"  {'ID':<14} {'Layer':<10} {'Score':>7}  {'Accesses':>8}  {'Content'}")
    print(f"  {'─' * 14} {'─' * 10} {'─' * 7}  {'─' * 8}  {'─' * 30}")
    for mem in mems:
        a = compute_activation(mem, config, now)
        if a >= 0.7:
            color = GREEN
        elif a >= 0.3:
            color = YELLOW
        elif a >= 0.1:
            color = RED
        else:
            color = f"{RED}{DIM}"
        layer_display = {"stm": "STM", "ltm": "LTM", "archived": "ARCHIVED"}.get(mem.layer, mem.layer)
        content = mem.content[:35] + ("..." if len(mem.content) > 35 else "")
        n_access = len(mem.access_times)
        print(f"  {DIM}{mem.id:<14}{RESET} {layer_display:<10} {color}{a:>7.4f}{RESET}  {n_access:>8}  {content}")
    print()


def pause(seconds=1.0):
    time.sleep(seconds)


def type_print(text, delay=0.025):
    for ch in text:
        sys.stdout.write(ch)
        sys.stdout.flush()
        time.sleep(delay)
    print()


def progress_bar(label, steps=20, total_val=0, unit="h"):
    for i in range(steps):
        pct = (i + 1) / steps
        bar = "█" * (i + 1) + "░" * (steps - i - 1)
        val = total_val * pct
        sys.stdout.write(f"\r  {DIM}{bar}{RESET} {val:.0f}{unit}")
        sys.stdout.flush()
        time.sleep(0.08)
    print()


# ── main demo ──

def main():
    from mcp_memory_server.consolidation import consolidate
    from mcp_memory_server.decay import compute_activation
    from mcp_memory_server.models import DecayConfig, Memory

    # Tuned config for demo visibility
    config = DecayConfig(lambda_base=0.05)
    memories = {}
    now = datetime.now(timezone.utc)

    header("mcp-memory-server  —  Cognitive Memory Demo")
    type_print("Every agent memory system is append-only. They never forget.")
    type_print("This one has a brain: ACT-R activation + FadeMem decay.")
    pause(0.8)

    # ── Step 1: Store memories ──
    step(1, "Storing 5 memories...")

    items = [
        ("Python async patterns for web scraping", "tech", ["python", "async"]),
        ("Python asyncio tutorial and best practices", "tech", ["python", "async"]),
        ("Meeting with Sarah about Q3 roadmap", "work", ["meeting"]),
        ("Recipe for homemade pasta carbonara", "personal", ["cooking"]),
        ("Git rebase workflow for clean history", "tech", ["git"]),
    ]

    for content, cat, tags in items:
        mem = Memory(content=content, category=cat, tags=tags,
                     created_at=now.isoformat(), last_accessed=now.isoformat(),
                     access_times=[now.isoformat()])
        memories[mem.id] = mem
        print(f"  {GREEN}+{RESET} {DIM}[{cat}]{RESET} {content}")
        pause(0.3)

    print()
    show_memories(memories, config, now)
    pause(1.5)

    # ── Step 2: Reinforce one memory ──
    step(2, "Reinforcing 'Python async patterns' with repeated access...")

    target = None
    for m in memories.values():
        if "async patterns" in m.content:
            target = m
            break

    for i in range(8):
        t = now + timedelta(minutes=i * 5)
        target.touch(t)
        print(f"  {GREEN}>{RESET} Access #{i + 2}  (+{i * 5}min)")
        pause(0.2)

    t_after = now + timedelta(minutes=40)
    print(f"\n  {BOLD}Reinforced memory now has 9 accesses vs 1 for others:{RESET}")
    show_memories(memories, config, t_after)
    pause(1.5)

    # ── Step 3: 2 hours pass ──
    step(3, "2 hours pass...")
    t_2h = now + timedelta(hours=2)
    progress_bar("Time", 20, 2, "h")
    print()
    print(f"  {BOLD}Reinforced memory holds strong, others start to fade:{RESET}")
    show_memories(memories, config, t_2h)
    pause(1.5)

    # ── Step 4: First consolidation ──
    step(4, "Running consolidation (the 'sleep cycle')...")
    pause(0.3)

    # Update strengths for consolidation
    for mem in memories.values():
        mem.strength = compute_activation(mem, config, t_2h)

    report = consolidate(memories, config, t_2h)

    actions = False
    for mid in report.get("promoted", []):
        mem = memories.get(mid)
        label = mem.content[:40] if mem else mid
        print(f"  {GREEN}▲ PROMOTED  STM → LTM{RESET}  {label}")
        actions = True
        pause(0.3)
    for desc in report.get("merged", []):
        print(f"  {CYAN}⊕ MERGED{RESET}    {desc}")
        actions = True
        pause(0.3)
    for mid in report.get("archived", []):
        mem = memories.get(mid)
        label = mem.content[:40] if mem else mid
        print(f"  {RED}▼ ARCHIVED{RESET}  {label}")
        actions = True
        pause(0.3)
    if not actions:
        print(f"  {DIM}(no transitions triggered at this point){RESET}")

    print()
    show_memories(memories, config, t_2h)
    pause(1.5)

    # ── Step 5: 12 more hours pass (14h total) ──
    step(5, "12 more hours pass... (14h total)")
    t_14h = now + timedelta(hours=14)
    progress_bar("Time", 20, 14, "h total")
    print()
    print(f"  {BOLD}LTM decays slowly, STM memories much weaker:{RESET}")
    show_memories(memories, config, t_14h)
    pause(1.5)

    # ── Step 6: Second consolidation ──
    step(6, "Second consolidation — cleaning up weak memories...")
    pause(0.3)

    for mem in memories.values():
        mem.strength = compute_activation(mem, config, t_14h)

    report2 = consolidate(memories, config, t_14h)

    for mid in report2.get("promoted", []):
        mem = memories.get(mid)
        label = mem.content[:40] if mem else mid
        print(f"  {GREEN}▲ PROMOTED{RESET}  {label}")
        pause(0.3)
    for mid in report2.get("demoted", []):
        mem = memories.get(mid)
        label = mem.content[:40] if mem else mid
        print(f"  {YELLOW}▼ DEMOTED{RESET}   {label}")
        pause(0.3)
    for mid in report2.get("archived", []):
        mem = memories.get(mid)
        label = mem.content[:40] if mem else mid
        print(f"  {RED}▼ ARCHIVED{RESET}  {label}")
        pause(0.3)
    for desc in report2.get("merged", []):
        print(f"  {CYAN}⊕ MERGED{RESET}    {desc}")
        pause(0.3)

    print()
    show_memories(memories, config, t_14h)
    pause(1.5)

    # ── Summary ──
    header("Result")
    archived = sum(1 for m in memories.values() if m.layer == "archived")
    ltm = sum(1 for m in memories.values() if m.layer == "ltm")
    stm = sum(1 for m in memories.values() if m.layer == "stm")
    total = len(memories)
    merged_count = len(report.get("merged", [])) + len(report2.get("merged", []))

    print(f"  Started with:    5 fresh memories")
    print(f"  After lifecycle: {GREEN}{ltm} long-term{RESET}, {YELLOW}{stm} short-term{RESET}, {RED}{archived} archived{RESET}")
    if merged_count:
        print(f"  Similar merged:  {CYAN}{merged_count}{RESET}")
    print()
    type_print("Frequently used memories survive and strengthen.")
    type_print("Neglected ones fade away. Similar ones merge.")
    type_print(f"{DIM}github.com/yaowubarbara/mcp-memory-server{RESET}", 0.02)
    print()


if __name__ == "__main__":
    main()
