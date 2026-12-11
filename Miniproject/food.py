from openai import OpenAI
from dotenv import load_dotenv
import os
from retriever import load_documents
from test_embedding import create_embedding
from similarity import cosine_similarity
documents = load_documents()
document_embeddings = {}
for filename, content in documents.items():
    document_embeddings[filename] = create_embedding(content)
load_dotenv()
client = OpenAI(
    base_url=os.getenv("BASE_URL"),
    api_key=os.getenv("API_KEY")
)
selected_recipe = None
def get_name(filename):
    name = os.path.splitext(os.path.basename(filename))[0]
    if "_" in name and name.split("_")[0].isdigit():
        name = name.split("_", 1)[1]
    return name.replace("_", " ").title()
def display_menu():
    print("\n========== RESTAURANT MENU ==========")
    for filename in sorted(documents):
        print(get_name(filename))
def place_order():
    global selected_recipe
    print("\n========== PLACE AN ORDER ==========")
    recipe_list = list(documents.keys())
    for i in range(len(recipe_list)):
        print(i + 1, ".", get_name(recipe_list[i]))
    choice = input("\nSelect your recipe: ")
    if choice.isdigit():
        choice = int(choice)
        if choice >= 1 and choice <= len(recipe_list):
            selected_recipe = recipe_list[choice - 1]
            print("\nRecipe:", get_name(selected_recipe))
            print("Your order has been placed successfully!")
        else:
            print("Invalid choice!")
    else:
        print("Please enter a valid number!")
def recipe_details():
    print("\n========== RECIPE DETAILS ==========")
    if selected_recipe is None:
        print("Please place an order first!")
        return
    user_input = get_name(selected_recipe)
    question_embedding = create_embedding(user_input)
    scored_docs = []
    for filename, embedding in document_embeddings.items():
        score = cosine_similarity(
            question_embedding,
            embedding
        )
        scored_docs.append((score, filename))
    scored_docs.sort(reverse=True)
    context = ""
    for score, filename in scored_docs[:2]:
        context += "\nRecipe: " + get_name(filename) + "\n"
        context += documents[filename] + "\n"
    prompt = f"""
    You are a restaurant chef.
    Give the preparation details for {user_input}.
    Use the following recipe information:
    {context}
    Explain the ingredients and preparation steps clearly.
    Do not mix different recipes.
    """
    response = client.chat.completions.create(
        model=os.getenv("MODEL"),
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    print("\n========== RECIPE PREPARATION ==========")
    print("Recipe:", user_input)
    print(response.choices[0].message.content)
def restaurant():
    while True:
        print("\n================================")
        print("       MY RESTAURANT")
        print("================================")
        print("1. MENU")
        print("2. PLACE AN ORDER")
        print("3. RECIPE DETAILS")
        print("4. EXIT")
        choice = input("\nEnter your choice: ")
        if choice == "1":
            display_menu()
        elif choice == "2":
            place_order()
        elif choice == "3":
            recipe_details()
        elif choice == "4":
            print("\nThank you! Visit Again.")
            break
        else:
            print("Invalid choice! Try again.")
restaurant()
