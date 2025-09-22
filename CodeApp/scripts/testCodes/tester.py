import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

print("Resolved SCRIPT_DIR:", SCRIPT_DIR)

RAW_PDF_DIR = os.path.join(SCRIPT_DIR, "../..", "data", "raw_pdfs")

print("Resolved RAW_PDF_DIR:", RAW_PDF_DIR)  # Debugging

for filename in sorted(os.listdir(RAW_PDF_DIR)):
    print(filename)


class Add:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def compute(self):
        return self.a + self.b

    def add(self, x):
        print(self.a + self.b + x)
        return self.a + self.b + x

    def adding(self,x):
        print(x + 1)
        return x + 1

    adding(1)


Add(3,3).add(3)