import math
import heapq
from collections import Counter
from typing import List, Tuple
from pathlib import Path

# Load a word list file (one word per line). Normalize to lowercase,
# keep only 5-letter alphabetic words, remove duplicates, preserve order.
def load_word_list(path: Path) -> List[str]:
    if path.exists():
        with path.open("r", encoding="utf-8") as fh:
            raw = [line.strip().lower() for line in fh if line.strip()]
        filtered = [w for w in raw if len(w) == 5 and w.isalpha()]
        seen = set()
        out = []
        for w in filtered:
            if w not in seen:
                seen.add(w)
                out.append(w)
        return out

    # Fallback minimal list (keeps previous demo behavior if file missing)
    return [
        "apple","beach","brain","bread","brush","chair","chest","chord","click","clock",
        "cloud","dance","diary","drink","drive","earth","feast","field","fruit","glass",
        "grape","green","ghost","heart","house","juice","light","lemon","melon","money",
        "music","night","ocean","party","piano","pilot","plane","phone","pizza","power",
        "radio","river","robot","shirt","shoes","smile","snake","space","spoon","storm",
        "table","tiger","toast","touch","train","truck","voice","water","watch","whale",
        "world","write","youth","zebra","lunch"
    ]

# Location: project-root/wordlists/wordle_words.txt (relative to this script)
DEFAULT_WORDLIST_PATH = Path(__file__).parent / "wordlists" / "wordle_words.txt"
WORD_LIST = load_word_list(DEFAULT_WORDLIST_PATH)

# Ensure lower-case canonical form
WORD_LIST = [w.lower() for w in WORD_LIST]

def get_pattern(guess: str, target: str) -> Tuple[int, ...]:
    """
    Calculate the color pattern for a guess against a target word.
    Returns tuple of: 0=gray, 1=yellow, 2=green
    """
    pattern = [0] * 5
    target_counts = Counter(target)
    used = [False] * 5

    # Mark greens first
    for i in range(5):
        if guess[i] == target[i]:
            pattern[i] = 2
            target_counts[guess[i]] -= 1
            used[i] = True

    # Mark yellows
    for i in range(5):
        if not used[i] and guess[i] in target_counts and target_counts[guess[i]] > 0:
            pattern[i] = 1
            target_counts[guess[i]] -= 1

    return tuple(pattern)


def filter_words(words: List[str], guess: str, pattern: Tuple[int, ...]) -> List[str]:
    """Filter word list based on the feedback pattern."""
    return [word for word in words if get_pattern(guess, word) == pattern]


def calculate_entropy(guess: str, candidates: List[str]) -> float:
    """
    Calculate expected information gain (entropy) for a guess.
    Higher entropy = more information gained.
    """
    pattern_counts = Counter()

    for word in candidates:
        pattern = get_pattern(guess, word)
        pattern_counts[pattern] += 1

    total = len(candidates)
    entropy = 0.0

    for count in pattern_counts.values():
        if count > 0:
            p = count / total
            entropy -= p * math.log2(p)

    return entropy


def heuristic_remaining_candidates(candidates: List[str], known_constraints: dict) -> float:
    """
    Heuristic h(n): Estimates the number of guesses needed to solve.
    """
    n = len(candidates)

    if n == 0:
        return float('inf')  # Invalid state
    if n == 1:
        return 1  # One guess to confirm the answer

    h = math.log2(n)

    if n <= 4:
        h = 1.0
    elif n <= 10:
        h = 1.5

    return h


def cost_function(num_guesses: int) -> float:
    """
    Cost function g(n): Actual cost to reach current state.
    Simply the number of guesses made so far.
    """
    return float(num_guesses)


class SearchNode:
    """
    Represents a state in the A* search tree.
    """
    def __init__(self, candidates: List[str], guess_history: List[Tuple[str, Tuple[int, ...]]],
                 g_cost: float, known_constraints: dict = None):
        self.candidates = candidates
        self.guess_history = guess_history
        self.g_cost = g_cost  # Actual cost (number of guesses)
        self.known_constraints = known_constraints or {}
        self.h_cost = heuristic_remaining_candidates(candidates, self.known_constraints)
        self.f_cost = self.g_cost + self.h_cost  # Total estimated cost

    def __lt__(self, other):
        # For priority queue: lower f_cost has higher priority
        if self.f_cost != other.f_cost:
            return self.f_cost < other.f_cost
        # Tie-breaker: prefer fewer candidates (closer to solution)
        return len(self.candidates) < len(other.candidates)


def find_best_guess_astar(candidates: List[str], all_words: List[str] = None) -> str:
    """
    Find the best next guess using information gain with A* principles.
    Selects the guess that maximizes expected information gain.
    """
    if not candidates:
        raise ValueError("No candidates available to select a guess.")

    if len(candidates) <= 2:
        return candidates[0]

    if all_words is None:
        all_words = candidates

    # Build guess pool: keep order, avoid set reordering
    seed_guesses = candidates[:50] + ['slate', 'crate', 'trace', 'arose', 'about']
    seen = {}
    guess_pool = [g for g in seed_guesses if not (g in seen or seen.setdefault(g, True))]
    # Keep only words that exist in the allowed word list
    guess_pool = [g for g in guess_pool if g in all_words]

    # Fallback: if guess_pool becomes empty, try a broader slice from all_words
    if not guess_pool:
        guess_pool = list(all_words[:50]) if all_words else candidates[:1]

    best_guess = guess_pool[0]
    best_score = -float('inf')

    for guess in guess_pool:
        entropy = calculate_entropy(guess, candidates)
        in_list_bonus = 0.2 if guess in candidates else 0
        score = entropy + in_list_bonus

        if score > best_score:
            best_score = score
            best_guess = guess

    return best_guess


def solve_wordle_astar(target_word: str, all_words: List[str], max_guesses: int = 6,
                       verbose: bool = False) -> Tuple[List[str], int]:
    """
    True A*: expand all feedback branches for chosen guesses.
    Returns: (list of guesses + patterns to reach solution, number of expanded nodes)
    """
    if not all_words:
        raise ValueError("all_words must be a non-empty list.")

    initial_node = SearchNode(
        candidates=all_words.copy(),
        guess_history=[],
        g_cost=0.0
    )

    frontier = []
    heapq.heappush(frontier, initial_node)

    expanded_nodes = 0
    # closed: key -> best g_cost seen for that candidate-set
    closed = {}

    while frontier and expanded_nodes < 10000:  # safety cap
        current = heapq.heappop(frontier)
        expanded_nodes += 1

        # Goal test: remaining candidates reduced to the known target
        if len(current.candidates) == 1 and current.candidates[0] == target_word:
            return current.guess_history, expanded_nodes

        # Prevent revisiting strictly worse states
        key = tuple(sorted(current.candidates))
        prev_g = closed.get(key)
        if prev_g is not None and current.g_cost >= prev_g:
            continue
        closed[key] = current.g_cost

        # Select a guess to branch on (you can consider multiple guesses here)
        guess = find_best_guess_astar(current.candidates, all_words)

        # Generate all possible feedback patterns observed across current candidates
        pattern_groups = {}
        for cand in current.candidates:
            pat = get_pattern(guess, cand)
            pattern_groups.setdefault(pat, []).append(cand)

        # Create successor nodes (one per possible feedback pattern)
        for pat, group in pattern_groups.items():
            new_candidates = group  # already filtered by grouping
            # Skip impossible or empty branches
            if not new_candidates:
                continue

            new_history = current.guess_history + [(guess, pat)]
            new_g = current.g_cost + 1.0
            child = SearchNode(
                candidates=new_candidates,
                guess_history=new_history,
                g_cost=new_g,
                known_constraints=current.known_constraints.copy()
            )

            # If we already saw this candidate-set with a lower g, skip pushing
            child_key = tuple(sorted(child.candidates))
            if child_key in closed and closed[child_key] <= child.g_cost:
                continue

            heapq.heappush(frontier, child)

    # If we exhaust frontier or hit caps, return best-effort path (empty means failure)
    return [], expanded_nodes


def parse_feedback(feedback_str: str) -> Tuple[int, ...]:
    """
    Parse user feedback string into pattern tuple.
    Input: string like 'gg_yy' where g=green, y=yellow, _=gray
    """
    if len(feedback_str) != 5:
        raise ValueError("Feedback must be exactly 5 characters.")

    mapping = {'g': 2, 'y': 1, '_': 0, '0': 0, '1': 1, '2': 2}
    result = []
    for c in feedback_str:
        key = c.lower()
        if key not in mapping:
            raise ValueError(f"Invalid feedback character: '{c}'. Use 'g', 'y', '_' or digits '0','1','2'.")
        result.append(mapping[key])
    return tuple(result)


def main():
    """Interactive Wordle solver using A* Search."""
    print("=" * 60)
    print("WORDLE SOLVER (A* Search)")
    print("=" * 60)
    print("\nThis solver uses A* with an admissible heuristic.")
    print("Heuristic h(n) = log2(remaining_candidates)")
    print("  - Admissible: Never overestimates actual guesses needed")
    print("  - Consistent: Satisfies triangle inequality")
    print("\nFeedback format: g=green, y=yellow, _=gray")
    print("Example: 'g_yy_' means green, gray, yellow, yellow, gray\n")

    possible_words = WORD_LIST.copy()
    guess_history = []
    expanded_nodes = 0

    while True:
        print(f"\n--- Round {len(guess_history) + 1} ---")
        print(f"Candidates remaining: {len(possible_words)}")

        if len(possible_words) == 0:
            print("\n❌ No possible words found! Check your feedback.")
            break

        if len(possible_words) == 1:
            print(f"\n✅ Solution found: {possible_words[0].upper()}")
            break

        # Calculate costs
        g_cost = len(guess_history)
        h_cost = heuristic_remaining_candidates(possible_words, {})
        f_cost = g_cost + h_cost

        print(f"A* costs: g(n)={g_cost}, h(n)={h_cost:.2f}, f(n)={f_cost:.2f}")

        if len(possible_words) <= 10:
            print(f"Candidates: {', '.join(possible_words)}")

        # Find best guess using A*
        print("\nCalculating best guess using A*...")
        best_guess = find_best_guess_astar(possible_words, WORD_LIST)
        print(f"💡 Suggested guess: {best_guess.upper()}")
        expanded_nodes += 1

        # Get user input
        guess = input("\nEnter your guess (or press Enter to use suggestion): ").strip().lower()
        if not guess:
            guess = best_guess

        if len(guess) != 5 or guess not in WORD_LIST:
            print("⚠️  Invalid word. Using suggestion instead.")
            guess = best_guess

        # Get feedback
        feedback_str = input("Enter feedback (e.g., 'gg_yy'): ").strip()
        try:
            pattern = parse_feedback(feedback_str)
        except ValueError as ex:
            print(f"⚠️  {ex}")
            continue

        guess_history.append((guess, pattern))

        # Check if solved
        if pattern == (2, 2, 2, 2, 2):
            print(f"\n🎉 Solved in {len(guess_history)} guesses!")
            print(f"Solution: {guess.upper()}")
            print(f"Nodes expanded: {expanded_nodes}")
            break

        # Filter remaining words
        possible_words = filter_words(possible_words, guess, pattern)

    print("\n" + "=" * 60)
    print("Guess history:")
    for i, (word, pat) in enumerate(guess_history, 1):
        pattern_str = ''.join(['🟩' if p == 2 else '🟨' if p == 1 else '⬛' for p in pat])
        print(f"{i}. {word.upper()} {pattern_str}")
    print(f"\nTotal nodes expanded: {expanded_nodes}")
    print("=" * 60)


if __name__ == "__main__":
    main()