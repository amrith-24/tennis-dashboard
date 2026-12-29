from src.features import PlayerState

state = PlayerState()

# Test 1: No previous matches
print("BEFORE ANY MATCHES")
print("H2H:", state.h2h_rate("A", "B"))
print("A win rate:", state.win_rate("A"))

# Test 2: A beats B
state.update("A", "B", "Hard")

print("\nAFTER A BEATS B")
print("H2H A vs B:", state.h2h_rate("A", "B"))
print("A win rate:", state.win_rate("A"))
print("B win rate:", state.win_rate("B"))

# Test 3: B beats A
state.update("B", "A", "Clay")

print("\nAFTER B BEATS A")
print("H2H A vs B:", state.h2h_rate("A", "B"))
print("A win rate:", state.win_rate("A"))
print("B win rate:", state.win_rate("B"))