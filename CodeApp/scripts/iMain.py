from CodeApp.scripts.cUserQuery import UserQuery
from CodeApp.scripts.cExtraction_chunking import ExtractionChunking
from CodeApp.scripts.utlity.InitializeSystem import InitializeSystem


class Main:
    def __init__(self):
        pass

if __name__ == "__main__":
    sys_init = InitializeSystem()
    sys_init.initialize_llm()
    # InitializeSystem.get_db()
    # answer = UserQuery().query_answer("what is the news about war-fighting readiness?")
    # print(f"Final is completing {answer}")
    #below code have to change in future to direct it from being run only when new pdf loaded
    ExtractionChunking().hit()
    Main()