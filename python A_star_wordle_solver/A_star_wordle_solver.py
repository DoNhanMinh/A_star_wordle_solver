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