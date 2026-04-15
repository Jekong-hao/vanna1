import random
from abc import ABC

import flask
from dashscope import Generation
from flask import Response
from vanna.base import VannaBase
from vanna.chromadb import ChromaDB_VectorStore
from vanna.flask import VannaFlaskApp
from vanna.flask.auth import AuthInterface
from content.assets import login_content
DEBUG_INFO = None


class SimplePassword(AuthInterface):
    def __init__(self, users: dict):
        self.users = users

    def get_user(self, flask_request) -> any:
        return flask_request.cookies.get('user')

    def is_logged_in(self, user: any) -> bool:
        return user is not None

    def override_config_for_user(self, user: any, config: dict) -> dict:
        return config

    def login_form(self) -> str:
        return login_content

    def login_handler(self, flask_request) -> str:
        email = flask_request.form['email']
        password = flask_request.form['password']
        # Find the user and password in the users dict
        for user in self.users:
            if user["email"] == email and user["password"] == password:
                response = flask.make_response('Logged in as ' + email)
                response.set_cookie('user', email)
                # Redirect to the main page
                response.headers['Location'] = '/'
                response.status_code = 302
                return response
        else:
            return 'Login failed'

    def callback_handler(self, flask_request) -> Response:
        user = flask_request.args['user']
        response = flask.make_response('Logged in as ' + user)
        response.set_cookie('user', user)
        return response

    def logout_handler(self, flask_request) -> Response:
        response = flask.make_response('Logged out')
        response.delete_cookie('user')
        return response


class QwenLLM(VannaBase, ABC):
    def __init__(self, config=None):
        super().__init__(config)
        self.model = config['model']
        self.api_key = config['api_key']

    def system_message(self, message: str):
        return {'role': 'system', 'content': message}

    def user_message(self, message: str):
        return {'role': 'user', 'content': message}

    def assistant_message(self, message: str):
        return {'role': 'assistant', 'content': message}

    def submit_prompt(self, prompt, **kwargs):
        resp = Generation.call(
            model=self.model,
            messages=prompt,
            seed=random.randint(1, 10000),
            result_format='message',
            api_key=self.api_key)
        answer = resp.output.choices[0].message.content
        global DEBUG_INFO
        DEBUG_INFO = (prompt, answer)
        return answer


class MyVanna(ChromaDB_VectorStore, QwenLLM):
    def __init__(self, config=None):
        ChromaDB_VectorStore.__init__(self, config=config)
        QwenLLM.__init__(self, config=config)

    def connect_to_trino(self, host, port, catalog, schema, user):
        import trino.dbapi
        import pandas as pd
        
        conn = trino.dbapi.connect(
            host=host,
            port=port,
            catalog=catalog,
            schema=schema,
            user=user
        )

        def run_sql_trino(sql):
            sql = sql.rstrip()
            if sql.endswith(';'):
                sql = sql[:-1]
            cs = conn.cursor()
            cs.execute(sql)
            results = cs.fetchall()
            df = pd.DataFrame(results, columns=[desc[0] for desc in cs.description])
            return df

        self.run_sql_is_set = True
        self.run_sql = run_sql_trino


if __name__ == '__main__':
    import trino.dbapi
    from vanna.base.base import VannaBase
    
    vn = MyVanna({'api_key': 'sk-17ed37d23c424d8a92f32d3570f48398', 'model': 'qwen-max', 'dialect': 'trino'})
    vn.connect_to_trino(
        host="172.20.11.214",
        catalog="hive",
        schema="default",
        user="hadoop",
        port=9090
    )

    flask_app = VannaFlaskApp(
        vn=vn,
        auth=SimplePassword(users=[{"email": "admin@example.com", "password": "123456"}]),
        allow_llm_to_see_data=True,
        title="hua.ai",
        subtitle="用于测试",
        show_training_data=True,
        sql=True,
        table=True,
        chart=False,
        summarization=False,
        ask_results_correct=True,
        index_html_path='/Users/taotao/PycharmProjects/vanna1.0/vanna1/tests/index.html'
    )

    flask_app.run(host="192.168.54.158", port=8084, use_reloader=False)
