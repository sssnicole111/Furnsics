import json

path = r'public\model\model.json'
with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

# Replace hard_swish with swish
new_text = text.replace('"hard_swish"', '"swish"')

with open(path, 'w', encoding='utf-8') as f:
    f.write(new_text)

print("Replaced hard_swish with swish in model.json")
