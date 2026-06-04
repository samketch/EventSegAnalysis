paths = [
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\12_years_visualchange.txt",
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\500Days_visualchange.txt",
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\backToFuture_visualchange.txt",
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\c4_visualchange.txt",
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\lms_visualchange.txt",
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\prestige_visualchange.txt",
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\pulpFiction_visualchange.txt",
    r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\shawshank_visualchange.txt",
]

def to_wsl(path):
    drive = path[0].lower()
    rest = path[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"

out_txt = r"C:\Users\Sam\Documents\GitHub\EventSegAnalysis\data\Embeddings\Visual_Embeddings\Frame_Embeddings\visualchange_wsl_paths.txt"

with open(out_txt, "w") as f:
    for p in paths:
        f.write(to_wsl(p) + "\n")

print("Saved:", out_txt)
