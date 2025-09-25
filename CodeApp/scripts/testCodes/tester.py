import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

print("Resolved SCRIPT_DIR:", SCRIPT_DIR)

RAW_PDF_DIR = os.path.join(SCRIPT_DIR, "../..", "data", "raw_pdfs")

print("Resolved RAW_PDF_DIR:", RAW_PDF_DIR)  # Debugging

for filename in sorted(os.listdir(RAW_PDF_DIR)):
    print(filename)


class Add:

    value = None
    def compute(self):
        return self.a + self.b

    def add(self, x):
        self.value = 1000
        print(self.a + self.b + x)
        return self.a + self.b + x

    def adding(x):

        print(f'{x} is the numper')

        print(x + 1)
        return x + 1

    def __init__(self, a = 10, b = 10):
        self.a = a
        self.b = b

        self.add(100)



    #adding(1)


#Add(3,3).add(3)
print(Add().value)
Add()
