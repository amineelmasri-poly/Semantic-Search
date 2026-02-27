import json
import numpy as np
import os

def generate_mock_db():
    fragments = [
        "Alpha-amylase recommended dosage is 2-5g per 100kg of flour.",
        "Ascorbic acid improves dough elasticity and works as an oxidizing agent.",
        "Typical usage of enzymes in pastry includes xylanase for better machinability.",
        "Sourdough fermentation increases lactic acid concentration enhancing flavor.",
        "Gluten network formation is crucial for bread volume and structure.",
        "Protease enzymes can reduce mixing time by softening the dough.",
        "Yeast thrives at temperatures between 25-30 degrees Celsius.",
        "Salt not only adds flavor but also regulates yeast activity.",
        "Water temperature plays a key role in final dough temperature.",
        "Malt extract is often used to provide fermentable sugars to yeast.",
        "Emulsifiers like DATEM improve volume and crumb softness in bread.",
        "Xylanase breaks down arabinoxylans, improving dough handling.",
        "High hydration doughs require folding to develop strength.",
        "Rye flour has less gluten-forming proteins compared to wheat flour.",
        "Baking soda requires an acid to react and produce carbon dioxide.",
        "Overmixing dough can lead to breakdown of the gluten structure.",
        "Enzymes are denatured during the baking process around 70C.",
        "Diastatic malt powder contains active enzymes unlike non-diastatic malt.",
        "Proofing humidity should be kept around 80-85% for bread.",
        "Glucose oxidase strengthens dough by oxidizing sulfhydryl groups."
    ]

    data = []
    for i, text in enumerate(fragments, 1):
        # random 384 dim vector to mimic all-MiniLM-L6-v2
        vec = np.random.rand(384).astype(np.float32)
        # create the string representation as output by the vector DB
        vec_str = "[" + ", ".join(map(str, vec.tolist())) + "]"
        
        item = {
            "id": i,
            "id_document": 100 + i,
            "texte_fragment": text,
            "vecteur": vec_str
        }
        data.append(item)

    file_path = os.path.join(os.path.dirname(__file__), "embeddings.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

    print(f"Mock database created at: {file_path}")

if __name__ == "__main__":
    generate_mock_db()
