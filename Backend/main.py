from app.api.router import create_interface

import utils.transport
import utils.session
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=True)