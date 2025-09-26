#from CodeApp.scripts.utlity.initialize_sys import LLM
from CodeApp.scripts.new_InitializeSystem import InitializeSystem
from CodeApp.scripts.new_UserQuery import UserQuery
from CodeApp.scripts.new_extraction_chunking import ExtractionChunking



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
        pass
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
    #LLM().initialize_llm()
    # InitializeSystem()
    sys_init = InitializeSystem()
    llm = sys_init.initialize_llm()
    db = InitializeSystem.get_db()
    #answer = UserQuery().query_answer("what is the news about war-fighting readiness?")
    #print(f"Final is completing {answer}")
    #below code have to change in future to direct it from being run only when new pdf loaded
    ExtractionChunking().hit()
    Main()