from google import genai

# add your API key
client = genai.Client(api_key="AIzaSyBtQ4OqznAFT6_E4IjllVtVbFVeu09qKzg")

print("PROMPT ENGINEERING APPLICATION USING GEMINI")

# ZERO SHOT
prompt1 = "Classify the sentiment of this sentence as Positive or Negative: The product quality is amazing and I love it."

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=prompt1,
)

print("\nZERO SHOT")
print(response.text)


# ONE SHOT
prompt2 = """
Example:
Sentence: I love this phone
Sentiment: Positive

Now classify:
Sentence: This laptop is very slow
Sentiment:
"""

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=prompt2,
)

print("\nONE SHOT")
print(response.text)


# FEW SHOT
prompt3 = """
Sentence: I love this product
Sentiment: Positive

Sentence: This service is terrible
Sentiment: Negative

Sentence: The experience was wonderful
Sentiment: Positive

Now classify:
Sentence: The food was awful
Sentiment:
"""

response = client.models.generate_content(
    model="gemini-2.0-flash",
    contents=prompt3,
)

print("\nFEW SHOT")
print(response.text)