from interface import TransformerInterface

sentences = [
    "i love animals",
    "you like machine learning",
    "transformers are powerful",
    "attention is all you need"
]

model = TransformerInterface(
    model_path="transformer.pth",
    sentences=sentences
)

print("Input  :", "i love animals")
print("Output :", model.translate("i love animals"))
