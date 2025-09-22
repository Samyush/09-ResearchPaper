from scripts.extraction_chunking import ExtractionChunking


class Helper:
    def assist(self):
        print("Helper is assisting")

class Utility:
    def perform(self):
        print("Utility is performing")

class Extra:
    def execute(self):
        print("Extra is executing")

class Final:
    def complete(self):
        print("Final is completing")
class Main:
    def __init__(self):
        print("Main class initialized")
        self.helper = Helper()
        self.helper.assist()
        self.utility = Utility()
        self.utility.perform()
        self.extra = Extra()
        self.extra.execute()
        self.final = Final()
        self.final.complete()
        print("Main class operations completed")

# main = Main()

if __name__ == "__main__":
    ExtractionChunking().hit()
    Main()