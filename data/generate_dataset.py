"""
Dataset generator for Food Calorie Category Predictor.
Generates ~500 realistic food records with nutritional data.
"""

import pandas as pd
import numpy as np

# Seed for reproducibility
np.random.seed(42)

# ---------------------------------------------------------------------------
# Raw food data: (name, protein, carbs, fat, fiber, sugar, calories, category)
# Values based on real nutritional databases (USDA / nutritionvalue.org)
# ---------------------------------------------------------------------------
FOOD_RECORDS = [
    # ── FRUITS ──────────────────────────────────────────────────────────────
    ("Apple",               0.3,  14.0,  0.2,  2.4, 10.0,   52, "Low Calories"),
    ("Banana",              1.1,  23.0,  0.3,  2.6, 12.0,   89, "Low Calories"),
    ("Orange",              0.9,  12.0,  0.1,  2.4,  9.4,   47, "Low Calories"),
    ("Strawberry",          0.8,   7.7,  0.4,  2.0,  4.9,   32, "Low Calories"),
    ("Watermelon",          0.6,   7.6,  0.2,  0.4,  6.2,   30, "Low Calories"),
    ("Grapes",              0.7,  18.1,  0.2,  0.9, 15.5,   69, "Low Calories"),
    ("Mango",               0.8,  15.0,  0.4,  1.6, 13.7,   60, "Low Calories"),
    ("Pineapple",           0.5,  13.1,  0.1,  1.4,  9.9,   50, "Low Calories"),
    ("Blueberry",           0.7,  14.5,  0.3,  2.4, 10.0,   57, "Low Calories"),
    ("Peach",               0.9,   9.5,  0.3,  1.5,  8.4,   39, "Low Calories"),
    ("Pear",                0.4,  15.2,  0.1,  3.1,  9.8,   57, "Low Calories"),
    ("Cherry",              1.1,  12.2,  0.2,  1.6,  8.5,   50, "Low Calories"),
    ("Kiwi",                1.1,  15.0,  0.5,  3.0,  9.0,   61, "Low Calories"),
    ("Papaya",              0.5,  11.0,  0.1,  1.7,  7.8,   43, "Low Calories"),
    ("Avocado",             2.0,   9.0, 15.0,  6.7,  0.7,  160, "Medium Calories"),
    ("Coconut Meat",        3.3,  15.2, 33.5,  9.0,  6.2,  354, "High Calories"),
    ("Dates",               1.8,  75.0,  0.2,  6.7, 63.4,  277, "High Calories"),
    ("Fig",                 0.8,  19.2,  0.3,  2.9, 16.3,   74, "Low Calories"),
    ("Lemon",               1.1,   9.3,  0.3,  2.8,  2.5,   29, "Low Calories"),
    ("Pomegranate",         1.7,  18.7,  1.2,  4.0, 13.7,   83, "Low Calories"),

    # ── VEGETABLES ──────────────────────────────────────────────────────────
    ("Broccoli",            2.8,   7.0,  0.4,  2.6,  1.7,   34, "Low Calories"),
    ("Spinach",             2.9,   3.6,  0.4,  2.2,  0.4,   23, "Low Calories"),
    ("Carrot",              0.9,  10.0,  0.2,  2.8,  4.7,   41, "Low Calories"),
    ("Tomato",              0.9,   3.9,  0.2,  1.2,  2.6,   18, "Low Calories"),
    ("Cucumber",            0.7,   3.6,  0.1,  0.5,  1.7,   15, "Low Calories"),
    ("Bell Pepper",         1.0,   6.0,  0.3,  2.1,  4.2,   31, "Low Calories"),
    ("Onion",               1.1,   9.3,  0.1,  1.7,  4.2,   40, "Low Calories"),
    ("Garlic",              6.4,  33.1,  0.5,  2.1,  1.0,  149, "Medium Calories"),
    ("Mushroom",            3.1,   3.3,  0.3,  1.0,  2.0,   22, "Low Calories"),
    ("Cauliflower",         1.9,   5.0,  0.3,  2.0,  1.9,   25, "Low Calories"),
    ("Sweet Potato",        1.6,  20.1,  0.1,  3.0,  4.2,   86, "Low Calories"),
    ("Pumpkin",             1.0,   6.5,  0.1,  0.5,  2.8,   26, "Low Calories"),
    ("Corn",                3.3,  19.0,  1.4,  2.7,  3.2,   86, "Low Calories"),
    ("Beetroot",            1.7,  10.0,  0.2,  2.8,  7.0,   43, "Low Calories"),
    ("Cabbage",             1.3,   5.8,  0.1,  2.5,  3.2,   25, "Low Calories"),
    ("Lettuce",             1.4,   2.9,  0.2,  1.3,  1.9,   17, "Low Calories"),
    ("Zucchini",            1.2,   3.1,  0.3,  1.0,  2.5,   17, "Low Calories"),
    ("Asparagus",           2.2,   3.9,  0.1,  2.1,  1.9,   20, "Low Calories"),
    ("Kale",                2.9,   8.8,  0.5,  3.6,  2.3,   43, "Low Calories"),

    # ── FAST FOOD ───────────────────────────────────────────────────────────
    ("Chicken Burger",     25.0,  35.0, 18.0,  2.0,  5.0,  420, "High Calories"),
    ("Beef Burger",        28.0,  40.0, 22.0,  2.0,  7.0,  480, "High Calories"),
    ("Double Cheeseburger",30.0,  46.0, 28.0,  2.0,  9.0,  560, "High Calories"),
    ("French Fries",        3.4,  41.0, 15.0,  3.8,  0.3,  312, "High Calories"),
    ("Hot Dog",            10.0,  18.0, 15.0,  0.8,  4.0,  242, "Medium Calories"),
    ("Pizza Slice",        12.0,  36.0, 10.0,  2.4,  3.6,  285, "High Calories"),
    ("Pepperoni Pizza",    15.0,  37.0, 14.0,  2.2,  3.8,  340, "High Calories"),
    ("Fried Chicken",      31.0,  11.0, 17.0,  0.8,  0.2,  320, "High Calories"),
    ("Chicken Nuggets",    15.0,  17.0, 12.0,  0.6,  0.5,  234, "Medium Calories"),
    ("Fish & Chips",       18.0,  42.0, 20.0,  2.5,  1.0,  420, "High Calories"),
    ("Shawarma",           22.0,  30.0, 16.0,  2.0,  3.0,  355, "High Calories"),
    ("Falafel Wrap",       14.0,  38.0, 12.0,  5.0,  3.0,  315, "High Calories"),
    ("Onion Rings",         4.0,  31.0, 15.0,  2.0,  3.0,  275, "High Calories"),
    ("Corn Dog",            6.0,  22.0, 14.0,  1.0,  5.0,  241, "Medium Calories"),
    ("Taco",               11.0,  18.0,  9.0,  2.0,  2.0,  200, "Medium Calories"),

    # ── DESSERTS ────────────────────────────────────────────────────────────
    ("Chocolate Cake",      5.0,  55.0, 20.0,  2.0, 38.0,  430, "High Calories"),
    ("Cheesecake",          6.0,  36.0, 22.0,  0.5, 25.0,  401, "High Calories"),
    ("Ice Cream Scoop",     3.5,  24.0,  7.0,  0.5, 21.0,  173, "Medium Calories"),
    ("Brownie",             4.0,  42.0, 18.0,  1.5, 30.0,  340, "High Calories"),
    ("Doughnut",            4.0,  31.0, 14.0,  0.8, 13.0,  269, "High Calories"),
    ("Tiramisu",            6.0,  32.0, 16.0,  0.5, 22.0,  295, "High Calories"),
    ("Apple Pie",           3.0,  38.0, 12.0,  2.0, 18.0,  277, "High Calories"),
    ("Chocolate Mousse",    5.0,  28.0, 14.0,  1.0, 22.0,  256, "High Calories"),
    ("Fruit Salad",         1.0,  16.0,  0.3,  2.0, 13.0,   70, "Low Calories"),
    ("Jello",               1.6,  18.0,  0.1,  0.0, 16.0,   80, "Low Calories"),
    ("Panna Cotta",         3.0,  25.0, 12.0,  0.0, 22.0,  225, "Medium Calories"),
    ("Waffles",             6.0,  36.0, 10.0,  1.2, 10.0,  250, "High Calories"),
    ("Crepe",               6.0,  28.0,  7.0,  1.0,  7.0,  196, "Medium Calories"),
    ("Macarons",            3.0,  35.0,  8.0,  0.5, 32.0,  220, "Medium Calories"),
    ("Creme Brulee",        5.0,  22.0, 18.0,  0.0, 20.0,  268, "High Calories"),

    # ── BREAKFAST ───────────────────────────────────────────────────────────
    ("Scrambled Eggs",     14.0,   1.6, 10.0,  0.0,  1.2,  149, "Medium Calories"),
    ("Oatmeal",             6.0,  27.0,  3.6,  4.0,  0.5,  158, "Medium Calories"),
    ("Pancakes",            6.0,  38.0,  5.0,  1.0, 10.0,  227, "Medium Calories"),
    ("French Toast",        9.0,  35.0, 11.0,  1.5, 12.0,  280, "High Calories"),
    ("Yogurt Parfait",      8.0,  28.0,  5.0,  1.5, 20.0,  190, "Medium Calories"),
    ("Granola",             8.0,  60.0, 10.0,  5.0, 20.0,  359, "High Calories"),
    ("Boiled Egg",          6.0,   0.6,  5.0,  0.0,  0.6,   78, "Low Calories"),
    ("Cheese Omelette",    18.0,   2.0, 16.0,  0.0,  1.5,  230, "Medium Calories"),
    ("Avocado Toast",       8.0,  28.0, 14.0,  6.0,  2.0,  270, "High Calories"),
    ("Bagel",              10.0,  48.0,  1.5,  2.0,  5.0,  245, "Medium Calories"),
    ("Croissant",           7.0,  46.0, 19.0,  2.0,  9.0,  393, "High Calories"),
    ("Muffin",              4.0,  48.0, 12.0,  1.5, 28.0,  313, "High Calories"),
    ("Smoothie Bowl",       5.0,  42.0,  4.0,  4.0, 28.0,  224, "Medium Calories"),
    ("Cereal with Milk",    9.0,  45.0,  4.0,  3.0, 16.0,  260, "High Calories"),
    ("Toast with Butter",   5.0,  26.0,  8.0,  1.0,  2.0,  196, "Medium Calories"),

    # ── DRINKS ──────────────────────────────────────────────────────────────
    ("Orange Juice",        0.7,  10.4,  0.2,  0.2,  8.4,   45, "Low Calories"),
    ("Coca Cola (330ml)",   0.0,  35.0,  0.0,  0.0, 35.0,  139, "Medium Calories"),
    ("Whole Milk",          3.4,   5.0,  3.7,  0.0,  5.1,   61, "Low Calories"),
    ("Latte",               8.0,  14.0,  6.0,  0.0, 13.0,  142, "Medium Calories"),
    ("Green Tea",           0.0,   0.0,  0.0,  0.0,  0.0,    2, "Low Calories"),
    ("Black Coffee",        0.3,   0.0,  0.0,  0.0,  0.0,    5, "Low Calories"),
    ("Protein Shake",      30.0,  15.0,  5.0,  1.5,  8.0,  230, "Medium Calories"),
    ("Energy Drink",        0.8,  28.0,  0.1,  0.0, 26.0,  110, "Medium Calories"),
    ("Smoothie",            3.0,  30.0,  1.0,  3.0, 22.0,  136, "Medium Calories"),
    ("Apple Juice",         0.1,  11.7,  0.1,  0.1, 10.2,   46, "Low Calories"),
    ("Beer (330ml)",        1.6,  13.0,  0.0,  0.0,  0.0,  153, "Medium Calories"),
    ("Red Wine (150ml)",    0.1,   4.0,  0.0,  0.0,  1.0,  125, "Medium Calories"),
    ("Chocolate Milk",      8.0,  26.0,  5.0,  1.0, 24.0,  190, "Medium Calories"),
    ("Coconut Water",       0.7,   9.0,  0.2,  1.1,  6.0,   46, "Low Calories"),
    ("Lemonade",            0.1,  11.0,  0.2,  0.1, 10.0,   41, "Low Calories"),

    # ── SEAFOOD ─────────────────────────────────────────────────────────────
    ("Grilled Salmon",     27.0,   0.0, 12.0,  0.0,  0.0,  220, "Medium Calories"),
    ("Tuna Steak",         29.0,   0.0,  5.0,  0.0,  0.0,  184, "Medium Calories"),
    ("Shrimp",             24.0,   0.9,  1.7,  0.0,  0.0,  119, "Low Calories"),
    ("Crab",               19.0,   0.0,  1.8,  0.0,  0.0,   97, "Low Calories"),
    ("Lobster",            22.0,   1.5,  0.9,  0.0,  0.0,  102, "Low Calories"),
    ("Cod",                20.0,   0.0,  0.7,  0.0,  0.0,   82, "Low Calories"),
    ("Fried Shrimp",       18.0,  14.0, 10.0,  0.5,  0.5,  222, "Medium Calories"),
    ("Fish Tacos",         18.0,  30.0, 10.0,  3.0,  4.0,  290, "High Calories"),
    ("Clam Chowder",        9.0,  14.0,  5.0,  0.5,  2.5,  160, "Medium Calories"),
    ("Sushi Roll",          9.0,  28.0,  2.5,  1.5,  2.0,  175, "Medium Calories"),
    ("Calamari",           15.0,  12.0,  6.0,  0.5,  0.5,  175, "Medium Calories"),
    ("Oysters",             9.0,   6.0,  3.0,  0.0,  0.5,   90, "Low Calories"),
    ("Mussels",            18.0,   3.7,  2.2,  0.0,  0.0,  105, "Low Calories"),

    # ── CHICKEN ─────────────────────────────────────────────────────────────
    ("Grilled Chicken",    31.0,   0.0,  3.6,  0.0,  0.0,  165, "Medium Calories"),
    ("Chicken Breast",     31.0,   0.0,  3.6,  0.0,  0.0,  165, "Medium Calories"),
    ("Roasted Chicken",    27.0,   0.0,  7.4,  0.0,  0.0,  187, "Medium Calories"),
    ("Chicken Tikka",      28.0,   5.0, 10.0,  1.0,  3.0,  220, "Medium Calories"),
    ("Chicken Curry",      20.0,   8.0, 14.0,  1.5,  3.0,  240, "Medium Calories"),
    ("Buffalo Wings",      24.0,   2.0, 18.0,  0.0,  2.0,  270, "High Calories"),
    ("Chicken Alfredo",    22.0,  42.0, 18.0,  2.0,  3.0,  420, "High Calories"),
    ("Chicken Quesadilla", 22.0,  36.0, 16.0,  2.0,  2.0,  380, "High Calories"),
    ("Chicken Salad",      25.0,   8.0,  8.0,  2.5,  3.0,  204, "Medium Calories"),

    # ── BEEF ────────────────────────────────────────────────────────────────
    ("Grilled Steak",      31.0,   0.0, 15.0,  0.0,  0.0,  271, "High Calories"),
    ("Beef Meatballs",     18.0,   7.0, 14.0,  0.5,  2.0,  226, "Medium Calories"),
    ("Beef Tacos",         16.0,  20.0, 10.0,  2.0,  2.0,  243, "Medium Calories"),
    ("Beef Stew",          18.0,  15.0,  8.0,  2.5,  4.0,  205, "Medium Calories"),
    ("Lasagna",            16.0,  32.0, 14.0,  2.5,  5.0,  325, "High Calories"),
    ("Beef Ribs",          25.0,   0.0, 22.0,  0.0,  0.0,  301, "High Calories"),
    ("Ground Beef",        26.0,   0.0, 20.0,  0.0,  0.0,  289, "High Calories"),
    ("Meatloaf",           18.0,  14.0, 15.0,  1.0,  5.0,  265, "High Calories"),

    # ── RICE ────────────────────────────────────────────────────────────────
    ("White Rice",          2.7,  28.0,  0.3,  0.4,  0.1,  130, "Medium Calories"),
    ("Brown Rice",          2.6,  23.0,  0.9,  1.8,  0.3,  111, "Low Calories"),
    ("Fried Rice",          4.5,  31.0,  5.5,  1.0,  1.5,  194, "Medium Calories"),
    ("Chicken Fried Rice", 12.0,  32.0,  8.0,  1.5,  2.0,  250, "Medium Calories"),
    ("Biryani",            18.0,  40.0, 14.0,  2.0,  4.0,  375, "High Calories"),
    ("Risotto",             7.0,  34.0,  8.0,  1.0,  2.0,  235, "Medium Calories"),
    ("Paella",             18.0,  35.0, 10.0,  1.5,  3.0,  302, "High Calories"),
    ("Sushi Rice",          3.0,  38.0,  0.5,  0.5,  1.5,  168, "Medium Calories"),

    # ── PASTA ───────────────────────────────────────────────────────────────
    ("Spaghetti Bolognese",20.0,  45.0, 12.0,  3.0,  5.0,  370, "High Calories"),
    ("Pasta Carbonara",    18.0,  46.0, 18.0,  2.0,  2.0,  420, "High Calories"),
    ("Penne Arrabiata",     7.0,  42.0,  5.0,  3.0,  4.0,  245, "Medium Calories"),
    ("Mac and Cheese",     12.0,  48.0, 16.0,  2.0,  6.0,  380, "High Calories"),
    ("Pasta Salad",         6.0,  30.0,  6.0,  2.5,  3.0,  200, "Medium Calories"),
    ("Fettuccine Alfredo", 16.0,  45.0, 22.0,  2.0,  3.0,  450, "High Calories"),
    ("Tortellini",         14.0,  40.0, 10.0,  2.0,  3.0,  310, "High Calories"),
    ("Lasagna Veggie",      9.0,  33.0, 10.0,  3.5,  5.0,  260, "High Calories"),

    # ── SNACKS ──────────────────────────────────────────────────────────────
    ("Potato Chips",        7.0,  51.0, 35.0,  4.5,  0.3,  536, "High Calories"),
    ("Popcorn",             3.0,  23.0,  4.0,  4.5,  0.3,  138, "Medium Calories"),
    ("Nachos",              4.0,  18.0, 10.0,  1.5,  1.0,  176, "Medium Calories"),
    ("Trail Mix",           8.0,  38.0, 22.0,  4.5, 16.0,  393, "High Calories"),
    ("Peanuts",            26.0,  16.0, 49.0,  8.0,  4.0,  567, "High Calories"),
    ("Almonds",            21.0,  22.0, 49.0, 12.5,  4.4,  579, "High Calories"),
    ("Cashews",            18.0,  30.0, 44.0,  3.3,  5.9,  553, "High Calories"),
    ("Pretzels",            9.0,  75.0,  4.0,  3.0,  4.0,  380, "High Calories"),
    ("Rice Cakes",          2.5,  23.0,  0.7,  0.4,  0.3,  105, "Low Calories"),
    ("Granola Bar",         4.0,  33.0,  8.0,  2.5, 16.0,  220, "Medium Calories"),
    ("Crackers",            4.0,  22.0,  5.0,  1.0,  2.0,  150, "Medium Calories"),
    ("Hummus",              5.0,  14.0,  8.0,  4.0,  2.0,  166, "Medium Calories"),
    ("Guacamole",           2.0,   9.0, 15.0,  6.7,  0.9,  150, "Medium Calories"),
    ("Cheese Sticks",       7.0,   7.0, 11.0,  0.5,  0.5,  163, "Medium Calories"),
    ("Beef Jerky",         33.0,   3.0,  7.0,  0.5,  3.0,  206, "Medium Calories"),

    # ── BAKERY ──────────────────────────────────────────────────────────────
    ("White Bread Slice",   3.0,  14.0,  1.0,  0.6,  1.4,   79, "Low Calories"),
    ("Whole Wheat Bread",   4.0,  12.0,  1.1,  1.9,  1.6,   82, "Low Calories"),
    ("Sourdough",           4.0,  20.0,  0.6,  0.8,  0.8,   99, "Low Calories"),
    ("Ciabatta",            4.5,  22.0,  1.5,  1.0,  0.5,  115, "Low Calories"),
    ("Baguette",            4.0,  26.0,  0.6,  0.8,  1.0,  120, "Medium Calories"),
    ("Garlic Bread",        5.0,  30.0, 10.0,  1.5,  2.0,  235, "Medium Calories"),
    ("Pita Bread",          5.0,  33.0,  1.2,  1.5,  0.8,  165, "Medium Calories"),
    ("Brioche",             8.0,  40.0, 14.0,  1.0, 10.0,  318, "High Calories"),
    ("Cinnamon Roll",       6.0,  56.0, 14.0,  1.5, 28.0,  380, "High Calories"),
    ("Pain au Chocolat",    6.0,  38.0, 18.0,  1.5, 15.0,  340, "High Calories"),
    ("Scone",               5.0,  38.0, 12.0,  1.5, 10.0,  280, "High Calories"),

    # ── TRADITIONAL FOODS ───────────────────────────────────────────────────
    ("Hummus Plate",        8.0,  30.0, 12.0,  8.0,  3.0,  260, "High Calories"),
    ("Falafel",             6.0,  18.0,  7.0,  3.5,  2.0,  160, "Medium Calories"),
    ("Moussaka",           16.0,  16.0, 14.0,  2.5,  4.0,  258, "High Calories"),
    ("Dolma",               4.0,  18.0,  6.0,  2.0,  1.5,  145, "Medium Calories"),
    ("Tagine",             20.0,  22.0, 10.0,  3.5,  5.0,  260, "High Calories"),
    ("Couscous",            6.0,  36.0,  0.6,  2.4,  0.4,  176, "Medium Calories"),
    ("Injera",              6.0,  50.0,  0.8,  2.5,  1.5,  233, "Medium Calories"),
    ("Tom Yum Soup",        8.0,   6.0,  3.0,  0.5,  2.0,   80, "Low Calories"),
    ("Pad Thai",           15.0,  42.0, 10.0,  2.0,  5.0,  330, "High Calories"),
    ("Pho",                15.0,  34.0,  3.0,  1.5,  3.0,  215, "Medium Calories"),
    ("Kimchi",              2.0,   4.0,  0.5,  2.0,  2.0,   23, "Low Calories"),
    ("Miso Soup",           5.0,   7.0,  1.5,  1.0,  2.0,   60, "Low Calories"),
    ("Gyoza",               6.0,  16.0,  5.0,  1.0,  1.5,  135, "Medium Calories"),
    ("Spring Roll",         5.0,  22.0,  7.0,  1.5,  2.0,  165, "Medium Calories"),
    ("Naan Bread",          8.0,  42.0,  5.0,  2.0,  3.0,  262, "High Calories"),

    # ── SALADS ──────────────────────────────────────────────────────────────
    ("Green Salad",         2.0,   5.0,  0.3,  2.0,  2.5,   30, "Low Calories"),
    ("Caesar Salad",        8.0,  12.0, 14.0,  2.5,  3.0,  210, "Medium Calories"),
    ("Greek Salad",         4.0,   8.0, 10.0,  2.5,  4.5,  140, "Medium Calories"),
    ("Nicoise Salad",      15.0,  14.0, 12.0,  3.0,  4.0,  230, "Medium Calories"),
    ("Caprese Salad",       8.0,   4.0, 12.0,  0.5,  3.0,  154, "Medium Calories"),
    ("Coleslaw",            1.5,  12.0,  6.0,  2.0,  7.0,  105, "Low Calories"),
    ("Waldorf Salad",       3.0,  16.0,  9.0,  2.5,  9.0,  155, "Medium Calories"),
    ("Tuna Salad",         20.0,   5.0, 10.0,  1.0,  2.5,  190, "Medium Calories"),
    ("Quinoa Salad",        8.0,  20.0,  7.0,  3.5,  3.0,  180, "Medium Calories"),
    ("Egg Salad",          10.0,   4.0, 12.0,  0.5,  2.0,  165, "Medium Calories"),

    # ── HEALTHY FOODS ───────────────────────────────────────────────────────
    ("Quinoa Bowl",        12.0,  30.0,  7.0,  5.0,  3.0,  230, "Medium Calories"),
    ("Lentil Soup",         9.0,  20.0,  1.5,  7.0,  3.0,  130, "Medium Calories"),
    ("Chickpea Curry",     10.0,  22.0,  6.0,  6.5,  4.0,  190, "Medium Calories"),
    ("Tofu Stir Fry",      12.0,  15.0,  8.0,  3.0,  4.0,  185, "Medium Calories"),
    ("Edamame",            12.0,   8.0,  5.0,  5.0,  2.0,  122, "Low Calories"),
    ("Black Bean Bowl",    12.0,  22.0,  4.0,  8.0,  3.0,  170, "Medium Calories"),
    ("Veggie Buddha Bowl", 10.0,  38.0,  9.0,  7.0,  6.0,  270, "High Calories"),
    ("Cottage Cheese",     11.0,   3.4,  4.3,  0.0,  2.7,   98, "Low Calories"),
    ("Greek Yogurt",       10.0,   3.6,  0.4,  0.0,  3.2,   59, "Low Calories"),
    ("Almond Butter",      21.0,  19.0, 50.0,  10.0, 4.5,  614, "High Calories"),
    ("Peanut Butter",      25.0,  20.0, 50.0,   6.0, 9.0,  588, "High Calories"),
    ("Flaxseeds",           5.0,   8.5, 12.0,  6.6,  0.4,  150, "Medium Calories"),
    ("Chia Seeds",          5.0,  12.0, 10.0,  10.6, 0.0,  138, "Medium Calories"),
    ("Sunflower Seeds",    21.0,  20.0, 51.0,   8.6, 2.6,  584, "High Calories"),
    ("Walnuts",            15.0,  14.0, 65.0,   6.7, 2.6,  654, "High Calories"),
]

def build_dataframe(records):
    """Convert list of tuples to a clean pandas DataFrame."""
    columns = ["Food_Name", "Protein", "Carbohydrates", "Fat",
               "Fiber", "Sugar", "Calories", "Category"]
    df = pd.DataFrame(records, columns=columns)
    return df


def augment_dataset(df, target_size=500):
    """
    Augment dataset by adding small Gaussian noise to numeric columns.
    This creates realistic variation while keeping nutritional plausibility.
    """
    numeric_cols = ["Protein", "Carbohydrates", "Fat", "Fiber", "Sugar", "Calories"]
    augmented_rows = []
    needed = target_size - len(df)

    for _ in range(needed):
        # Pick a random row to slightly vary
        row = df.sample(1).iloc[0].copy()
        for col in numeric_cols:
            noise_pct = np.random.uniform(0.02, 0.08)   # 2–8% variation
            noise = row[col] * noise_pct * np.random.choice([-1, 1])
            row[col] = round(max(0.0, row[col] + noise), 1)
        # Append a suffix so food names stay unique
        row["Food_Name"] = row["Food_Name"] + f" (var{_ + 1})"
        augmented_rows.append(row)

    augmented_df = pd.DataFrame(augmented_rows, columns=df.columns)
    full_df = pd.concat([df, augmented_df], ignore_index=True)
    return full_df


def main():
    df_base = build_dataframe(FOOD_RECORDS)
    df_full = augment_dataset(df_base, target_size=500)
    df_full = df_full.sample(frac=1, random_state=42).reset_index(drop=True)

    df_full.to_csv("data/food_dataset.csv", index=False)
    print(f"Dataset saved: {len(df_full)} records -> data/food_dataset.csv")
    print(df_full["Category"].value_counts())


if __name__ == "__main__":
    main()
