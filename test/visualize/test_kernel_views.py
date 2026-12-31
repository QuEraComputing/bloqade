import json
from html import unescape
from html.parser import HTMLParser

import pytest
from bloqade.types import Qubit
from kirin.prelude import basic_no_opt

from bloqade import squin, visualize


@squin.kernel
def bell(a: Qubit, b: Qubit):
    squin.h(a)
    squin.cx(a, b)


@squin.kernel
def feedback(flag: bool):
    q = squin.qalloc(3)
    bell(q[0], q[1])
    if squin.is_one(squin.measure(q[0])):
        squin.x(q[1])
    else:
        squin.z(q[1])
    for i in range(2):
        squin.h(q[i])
        if flag:
            squin.cx(q[i], q[2])
    return squin.broadcast.measure(q)


@basic_no_opt
def add(x: int):
    return x + 1


def payload(view):
    html = view.to_html()
    return json.loads(html.split('id="bloqade-data">', 1)[1].split("</script>", 1)[0])


def test_views_choose_dialects_and_do_not_need_python_source(tmp_path):
    method = feedback.similar()
    method.py_func = None
    method.sym_name = "renamed"
    before = list(method.callable_region.walk())
    both = visualize.draw(method)
    info = payload(both)
    assert info["name"] == "renamed"
    assert info["circuit"] == payload(visualize.circuit(method))["circuit"]
    assert info["ir"] == payload(visualize.pretty_print(method))["ir"]
    assert not info["circuit"]["warnings"]
    assert "circuit" not in payload(visualize.pretty_print(method))
    assert "ir" not in payload(visualize.circuit(method))
    assert "circuit" not in payload(visualize.draw(add))
    assert payload(visualize.draw(add))["ir"]["nodes"]["s0"]["name"] == "func.func"
    assert list(method.callable_region.walk()) == before
    method.verify()
    dest = tmp_path / "method.html"
    both.save(dest)
    assert dest.read_text(encoding="utf-8") == both.to_html()
    assert both.to_html() in unescape(both._repr_html_())
    assert 'sandbox="allow-scripts"' in both._repr_html_()
    with pytest.raises(ValueError, match="pretty_print"):
        visualize.circuit(add)
    with pytest.raises(TypeError, match="ir.Method"):
        visualize.draw(lambda: None)


def test_labels_are_inert_and_export_is_self_contained():
    method = feedback.similar()
    method.sym_name = '</script><img src=x onerror="alert(1)"> & π'
    view = visualize.draw(method)
    assert payload(view)["name"] == method.sym_name
    assert "<img" not in view.to_html()
    assert "<img" not in view._repr_html_()

    class Check(HTMLParser):
        def handle_starttag(self, tag, attrs):
            assert tag not in {"img", "link", "object", "embed", "base"}
            assert not {"src", "href"} & dict(attrs).keys()

    Check().feed(view.to_html())
