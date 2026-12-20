"""validate_inputs link-shape matrix, run against a given ComfyUI tree."""
import asyncio
import sys

tree = sys.argv[1]
sys.path.insert(0, r"D:\AI Code\comfyui\review-probes\pkgs")
sys.path.insert(0, tree)

from comfy.cli_args import args as _args  # noqa: E402
_args.cpu = True
import execution  # noqa: E402
import nodes  # noqa: E402
from comfy_execution.graph_utils import is_link  # noqa: E402


class LinkList(list):
    pass


class NodeId(str):
    pass


def mk(value):
    return {
        "1": {"class_type": "SrcNode", "inputs": {}},
        "2": {"class_type": "SinkNode", "inputs": {"value": value}},
    }


async def check(value):
    prompt = mk(value)
    validated = {}
    try:
        valid, errors, node = await execution.validate_inputs("p", prompt, "2", validated)
        kinds = sorted({e.get("type", "?") for e in errors}) if errors else []
        return f"valid={valid} errors={kinds}"
    except BaseException as exc:
        return f"RAISED {type(exc).__name__}: {exc}"


def main():
    print(f"tree={tree}")
    print(f"execution module: {execution.__file__}")

    class SrcNode:
        INPUT_TYPES = staticmethod(lambda: {"required": {}})
        RETURN_TYPES = ("INT",)
        FUNCTION = "f"

        def f(self):
            return (1,)

    class SinkNode:
        INPUT_TYPES = staticmethod(lambda: {"required": {"value": ("INT",)}})
        RETURN_TYPES = ()
        FUNCTION = "f"

        def f(self, value):
            return ()

    nodes.NODE_CLASS_MAPPINGS["SrcNode"] = SrcNode
    nodes.NODE_CLASS_MAPPINGS["SinkNode"] = SinkNode

    cases = [
        ("plain_link[str,int]", ["1", 0]),
        ("link[str,float_index]", ["1", 0.0]),
        ("link[str,negative_index]", ["1", -1]),
        ("link[str,bool_index]", ["1", True]),
        ("link[list_subclass]", LinkList(["1", 0])),
        ("link[str_subclass_nodeid]", [NodeId("1"), 0]),
        ("link[len1]", ["1"]),
        ("link[len3]", ["1", 0, 0]),
        ("widget_two_int_list", [3, 5]),
        ("widget_two_str_list", ["a", "b"]),
        ("link_tuple", ("1", 0)),
    ]
    print("\nvalidate_inputs('2') behaviour:")
    for case in cases:
        label, value = case[0], case[1]
        print(f"  {label:26} is_link={is_link(value)!s:5} {asyncio.run(check(value))}")


if __name__ == "__main__":
    main()


