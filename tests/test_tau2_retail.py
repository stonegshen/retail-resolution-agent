"""Exercise the installed retail environment without a model or API keys."""


def test_retail_integration(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    from tau2.domains.retail.environment import get_environment, get_tasks
    from tau2.user.user_simulator import get_global_user_sim_guidelines

    env = get_environment()
    assert "## Cancel pending order" in env.get_policy()
    assert "## Return delivered order" in env.get_policy()
    assert get_global_user_sim_guidelines().strip()
    assert get_global_user_sim_guidelines(use_tools=True).strip()

    names = {tool.openai_schema["function"]["name"] for tool in env.get_tools()}
    assert len(names) == 16
    assert {"cancel_pending_order", "return_delivered_order_items"} <= names

    db = env.tools.db
    assert (len(db.products), len(db.users), len(db.orders)) == (50, 500, 1000)
    order_id = next(iter(db.orders))
    before = env.get_db_hash()
    order = env.use_tool("get_order_details", order_id=order_id)
    assert order.order_id == order_id
    assert env.get_db_hash() == before

    base = {task.id for task in get_tasks("base")}
    train = {task.id for task in get_tasks("train")}
    test = {task.id for task in get_tasks("test")}
    assert (len(base), len(train), len(test)) == (114, 74, 40)
    assert train | test == base
