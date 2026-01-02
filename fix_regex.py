with open('app.py', 'r', encoding='utf-8') as f:
    lines = f.readlines()

# Fix line 37 (index 36)
if len(lines) > 36:
    old_line = lines[36]
    print(f"Old line 37: {repr(old_line)}")
    # Replace the buggy pattern
    new_line = old_line.replace("[^\\-d\\-]", "[^\\d\\-]")
    lines[36] = new_line
    print(f"New line 37: {repr(new_line)}")

with open('app.py', 'w', encoding='utf-8') as f:
    f.writelines(lines)

print("Fixed!")
