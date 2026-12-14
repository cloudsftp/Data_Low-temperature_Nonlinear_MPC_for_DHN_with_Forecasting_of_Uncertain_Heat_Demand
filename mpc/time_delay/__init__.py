from pathlib import Path

from loguru import logger

# import rimulation
import pandas as pd
import networkx as nx

# from rimulation.types.topology import Node, Topology

from mpc.simulator.parsing import _read_output_csv


def compute_time_delay(
    network_config: Path,
    simulation_results: Path,
) -> None:
    topology, _ = rimulation.load_proprietary(network_config)  # type: ignore
    results = _read_output_csv(simulation_results)

    if len(topology.sources) > 1:
        raise RuntimeError("only topologies with one source supported")

    source_node = topology.sources[0].tgt
    # node_consumer_map = {cons.src: cons.name for cons in topology.consumers}
    consumer_node_map = {cons.name: cons.src for cons in topology.consumers}
    consumer_names = [name for name in consumer_node_map]

    target_consumers = find_target_consumers(results, consumer_names)
    target_nodes = [consumer_node_map[cons] for cons in target_consumers]

    logger.info(f"the consumers with the lowest average energy are: {target_consumers}")
    logger.info(f"the corresponding nodes are: {target_nodes}")

    graph = build_graph(topology, results)

    logger.info(f"built graph: {graph}")

    for consumer, target in zip(target_consumers, target_nodes):
        node_path = nx.shortest_path(
            graph,
            source=source_node,
            target=target,
            weight="v",
        )

        logger.info(f"shortest path to {consumer}: {' -> '.join(node_path)}")

        edge_path = [
            (u, v, min(graph[u][v], key=lambda k: graph[u][v][k]["t"]))
            for u, v in nx.utils.pairwise(node_path)
        ]

        time = sum([graph[u][v][k]["t"] for (u, v, k) in edge_path])
        logger.info(f"time: {time/60/60} h")


def find_target_consumers(
    results: pd.DataFrame,
    consumer_names: list[str],
    n: int = 3,
) -> list[str]:
    energies = results[[f"{name}.0.e" for name in consumer_names]].rename(
        columns=lambda column: column.removesuffix(".0.e")
    )

    mean_energy = energies.mean()
    coolest_consumers = mean_energy.sort_values().index.tolist()

    return coolest_consumers[:n]


def build_graph(
    topology: Topology,  # type: ignore
    results: pd.DataFrame,
) -> nx.MultiDiGraph:
    pipe_names = list({c.split(".")[0] for c in results.columns if ".v" in c})
    velocities = results[[f"{name}.v" for name in pipe_names]].rename(
        columns=lambda column: column.removesuffix(".v")
    )

    mean_velocity = velocities.mean()

    graph: nx.MultiDiGraph = nx.MultiDiGraph()

    added_nodes = set()
    for node in topology.nodes:
        if not node.feed:
            continue

        graph.add_node(node.name)
        added_nodes.add(node.name)

    pipe_names_topology = [p.name for p in topology.pipes]
    logger.debug(f"pipe names in topology: {pipe_names_topology}")

    for pipe in topology.pipes:
        src = pipe.src
        tgt = pipe.tgt

        if src not in graph or tgt not in graph:
            continue

        v = mean_velocity[pipe.name]

        if v < 0:
            src, tgt = tgt, src

        v = abs(v)
        try:
            length = topology.parameters.lengths[pipe.name]
        except:
            length = get_node(topology, src).position.flat_distance(
                get_node(topology, tgt).position
            )
        t = length / v

        graph.add_edge(
            src,
            tgt,
            pipe.name,
            t=t,
        )

    return graph


def get_node(topology: Topology, name: str) -> Node:  # type: ignore
    for node in topology.nodes:
        if node.name == name:
            return node

    raise RuntimeError(f"could not find node with name {name}")


def average_velocity(
    simulation_results: Path,
):
    results = _read_output_csv(simulation_results)

    velocity_cols = [c for c in results.columns if c.endswith("v")]
    average_velocities = results[velocity_cols].mean().abs().mean(axis=0)

    logger.info(f"average velocities: {average_velocities}")
