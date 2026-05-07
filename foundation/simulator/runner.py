from __future__ import annotations

import simpy

from foundation.config import DEFAULT_IMAGE_CACHE_CAPACITY_RATIO
from foundation.contracts.hooks import FaultHook, PlacementHook, PostEpisodeHook, RuntimeControlHook
from foundation.contracts.runtime import RuntimeMetrics
from foundation.entities import (
    JobRecord,
    RequestEvent,
    RuntimeEdgeNode,
    RuntimeUser,
    TaskRecord,
)
from foundation.environment.telemetry import RuntimeTelemetry
from foundation.environment.runtime import RuntimeEnvironment, RuntimeSimulationState
from foundation.metrics import DeploymentAccounting, RuntimeMetricsCollector
from foundation.simulator.reconfiguration import (
    ContainerHandle,
    ReconfigurationExecutor,
    create_container_handle,
    prewarm_node_layers,
)
from foundation.simulator.routing import LoadAwareRoutingPolicy


class SimulationRunner:
    def __init__(self, routing_policy=None):
        self.routing_policy = routing_policy or LoadAwareRoutingPolicy()

    def _build_context(self, scene) -> RuntimeSimulationState:
        simpy_env = simpy.Environment()
        edge_nodes = [
            RuntimeEdgeNode(
                definition=node,
                cache_capacity_bytes=self._derive_cache_capacity_bytes(node, scene),
            )
            for node in scene.edge_nodes
        ]
        runtime = RuntimeEnvironment(
            scene=scene,
            edge_nodes=edge_nodes,
            users=[RuntimeUser(definition=user) for user in scene.users],
        )
        accounting = DeploymentAccounting()
        metrics = RuntimeMetricsCollector()
        context = RuntimeSimulationState(
            simpy_env=simpy_env,
            runtime=runtime,
            metrics=metrics,
            deployment_accounting=accounting,
        )
        context.telemetry = RuntimeTelemetry()
        context.reconfiguration = ReconfigurationExecutor(context)
        return context

    def run(
        self,
        scene,
        placement_hook: PlacementHook,
        *,
        runtime_control_hook: RuntimeControlHook | None = None,
        post_episode_hook: PostEpisodeHook | None = None,
        fault_hook: FaultHook | None = None,
    ) -> RuntimeMetrics:
        context = self._build_context(scene)

        if fault_hook is not None:
            fault_hook.on_before_episode(context)

        context.placement_plan = placement_hook.plan(scene)
        self._materialize_placement(context)
        self._register_nodes(context)
        self._register_users(context)
        if runtime_control_hook is not None:
            context.simpy_env.process(self._runtime_control_loop(context, runtime_control_hook))

        context.simpy_env.run(until=scene.spec.episode_time_ms + 1)
        context.stop = True
        context.deployment_accounting.sync_resource_time(float(scene.spec.episode_time_ms))

        raw_metrics = context.metrics.finalize(
            accounting=context.deployment_accounting,
            num_instances=len(context.runtime.containers),
            scene_fingerprint=scene.fingerprint(),
            runtime_diagnostics=context.runtime_diagnostics,
        )
        if post_episode_hook is not None:
            post_episode_hook.on_episode_end(context, raw_metrics)
        return raw_metrics

    def _derive_cache_capacity_bytes(self, node, scene) -> int:
        if getattr(node, "cache_capacity_bytes", 0) > 0:
            return int(node.cache_capacity_bytes)
        reference_storage_mb = max((service.storage_mb for service in scene.services), default=2000)
        return int(node.max_containers * reference_storage_mb * DEFAULT_IMAGE_CACHE_CAPACITY_RATIO * 1024 * 1024)

    def _materialize_placement(self, context: RuntimeSimulationState) -> None:
        for node_id, layer_ids in context.placement_plan.prewarm_layers.items():
            prewarm_node_layers(context, node_id=int(node_id), layer_ids=tuple(layer_ids))
        for service_id, node_ids in context.placement_plan.placements.items():
            for node_id in node_ids:
                create_container_handle(context, service_id=service_id, node_id=node_id)

    def _register_nodes(self, context: RuntimeSimulationState) -> None:
        for node in context.runtime.edge_nodes:
            mailbox = simpy.Store(context.simpy_env)
            context.node_mailboxes[node.node_id] = mailbox
            context.simpy_env.process(self._node_loop(context, node.node_id))

    def _register_users(self, context: RuntimeSimulationState) -> None:
        for user in context.runtime.users:
            context.simpy_env.process(self._user_loop(context, user))

    def _runtime_control_loop(self, context: RuntimeSimulationState, hook: RuntimeControlHook):
        tick = max(1, int(getattr(hook, "tick_interval_ms", 1000)))
        while not context.stop and context.simpy_env.now < context.runtime.scene.spec.episode_time_ms:
            yield context.simpy_env.timeout(tick)
            hook.on_tick(context)

    def _user_loop(self, context: RuntimeSimulationState, runtime_user: RuntimeUser):
        scene = context.runtime.scene
        job_types = {job.job_type_id: job for job in scene.job_types}
        services_by_id = {service.service_id: service for service in scene.services}

        yield context.simpy_env.timeout(runtime_user.next_interval_ms())
        while context.simpy_env.now < scene.spec.episode_time_ms and not context.stop:
            if runtime_user.is_active(
                context.simpy_env.now,
                dynamic_enabled=scene.spec.dynamic_user_activity_enabled,
            ):
                runtime_user.maybe_move(
                    scene,
                    context.simpy_env.now,
                    mobility_enabled=scene.spec.mobility_enabled,
                )
                job_type = job_types[runtime_user.definition.job_type_id]
                job = JobRecord(
                    job_id=context.next_job_id(),
                    user_id=runtime_user.user_id,
                    job_type_id=job_type.job_type_id,
                    created_at_ms=context.simpy_env.now,
                )
                context.runtime.jobs.append(job)
                runtime_user.generated_requests += 1

                total_response_ms = 0.0
                total_wired_ms = 0.0
                total_wireless_ms = 0.0
                total_queue_ms = 0.0
                total_processing_ms = 0.0
                previous_stage_node_ids = (runtime_user.closest_node_id,)
                aborted = False

                for stage_index, stage_task_ids in enumerate(job_type.stage_task_ids):
                    origin_node_id = min(previous_stage_node_ids) if previous_stage_node_ids else runtime_user.closest_node_id
                    stage_assignments = []
                    for task_id in stage_task_ids:
                        task = job_type.task_by_id(task_id)
                        task_record = TaskRecord(
                            task_id=context.next_task_id(),
                            job_id=job.job_id,
                            task_name=task.task_id,
                            service_id=task.service_id,
                            created_at_ms=context.simpy_env.now,
                        )
                        context.runtime.tasks.append(task_record)
                        handle = self._select_container_handle(context, task.service_id, origin_node_id)
                        if handle is None:
                            total_response_ms = job_type.timeout_ms
                            aborted = True
                            break
                        stage_assignments.append((task, services_by_id[task.service_id], handle, task_record, stage_index))
                    if aborted:
                        break

                    stage_events = []
                    for task, service, handle, task_record, _stage_index in stage_assignments:
                        stage_event = context.simpy_env.event()
                        stage_events.append(stage_event)
                        context.simpy_env.process(
                            self._dispatch_task_request(
                                context=context,
                                runtime_user=runtime_user,
                                task=task,
                                service=service,
                                handle=handle,
                                origin_node_id=origin_node_id,
                                result_event=stage_event,
                                task_record=task_record,
                                job_type_id=job_type.job_type_id,
                            )
                        )

                    completed_stage_nodes = []
                    for stage_event in stage_events:
                        result = yield stage_event
                        total_wired_ms += result["wired_delay_ms"]
                        total_wireless_ms += result["wireless_delay_ms"]
                        total_queue_ms += result["queue_wait_ms"]
                        total_processing_ms += result["processing_ms"]
                        total_response_ms += (
                            result["wired_delay_ms"]
                            + result["wireless_delay_ms"]
                            + result["queue_wait_ms"]
                            + result["processing_ms"]
                        )
                        completed_stage_nodes.append(result["node_id"])

                    if completed_stage_nodes:
                        previous_stage_node_ids = tuple(completed_stage_nodes)

                timed_out = total_response_ms > job_type.timeout_ms
                if context.telemetry is not None:
                    context.telemetry.record_job_outcome(job_id=job.job_id, timed_out=timed_out)
                context.metrics.record_request(
                    response_time_ms=total_response_ms,
                    wired_delay_ms=total_wired_ms,
                    wireless_delay_ms=total_wireless_ms,
                    queueing_delay_ms=total_queue_ms,
                    processing_delay_ms=total_processing_ms,
                    timed_out=timed_out,
                )
                job.completed = not timed_out

            if context.simpy_env.now >= scene.spec.episode_time_ms:
                break
            yield context.simpy_env.timeout(runtime_user.next_interval_ms())

    def _dispatch_task_request(
        self,
        *,
        context: RuntimeSimulationState,
        runtime_user: RuntimeUser,
        task,
        service,
        handle: ContainerHandle,
        origin_node_id: int,
        result_event,
        task_record: TaskRecord,
        job_type_id: str,
    ):
        request = RequestEvent(
            request_id=context.next_request_id(),
            user_id=runtime_user.user_id,
            job_id=task_record.job_id,
            job_type_id=job_type_id,
            task_id=task.task_id,
            service_id=service.service_id,
            created_at_ms=context.simpy_env.now,
        )
        context.runtime.requests.append(request)

        wireless_ms = self._wireless_delay_ms(runtime_user, context.runtime.scene)
        wired_ms = 0.0 if origin_node_id == handle.instance.node_id else context.runtime.shortest_path_delay_ms(
            origin_node_id,
            handle.instance.node_id,
        )
        completion = context.simpy_env.event()
        envelope = {
            "request": request,
            "handle": handle,
            "service": service,
            "task": task,
            "completion": completion,
            "wired_delay_ms": wired_ms,
            "wireless_delay_ms": wireless_ms,
        }
        yield context.simpy_env.timeout(wireless_ms + wired_ms)
        request.arrival_at_node_ms = context.simpy_env.now
        yield context.node_mailboxes[handle.instance.node_id].put(envelope)
        result = yield completion
        task_record.completed = True
        if context.telemetry is not None:
            context.telemetry.record_request_completed(
                request=request,
                origin_node_id=origin_node_id,
                target_node_id=handle.instance.node_id,
                completed_at_ms=context.simpy_env.now,
            )
        result_event.succeed(
            {
                "node_id": handle.instance.node_id,
                "wired_delay_ms": wired_ms,
                "wireless_delay_ms": wireless_ms,
                "queue_wait_ms": result["queue_wait_ms"],
                "processing_ms": result["processing_ms"],
            }
        )

    def _node_loop(self, context: RuntimeSimulationState, node_id: int):
        mailbox = context.node_mailboxes[node_id]
        while not context.stop:
            envelope = yield mailbox.get()
            context.simpy_env.process(self._serve_request(context, envelope))

    def _serve_request(self, context: RuntimeSimulationState, envelope: dict):
        handle: ContainerHandle = envelope["handle"]
        request: RequestEvent = envelope["request"]
        service = envelope["service"]
        task = envelope["task"]
        completion = envelope["completion"]
        queue_enter_ms = context.simpy_env.now

        with handle.resource.request() as token:
            yield token
            queue_wait_ms = context.simpy_env.now - queue_enter_ms
            processing_ms = self._processing_time_ms(service, task)
            request.queue_wait_ms = queue_wait_ms
            request.processing_ms = processing_ms
            request.wired_delay_ms = envelope["wired_delay_ms"]
            request.wireless_delay_ms = envelope["wireless_delay_ms"]
            handle.instance.active_requests += 1
            yield context.simpy_env.timeout(processing_ms)
            handle.instance.active_requests -= 1
            handle.instance.processed_requests += 1
            handle.instance.total_processing_ms += processing_ms
            completion.succeed(
                {
                    "queue_wait_ms": queue_wait_ms,
                    "processing_ms": processing_ms,
                }
            )

    def _select_container_handle(self, context: RuntimeSimulationState, service_id: str, origin_node_id: int):
        return self.routing_policy.select_handle(context, service_id, origin_node_id)

    def _processing_time_ms(self, service, task) -> float:
        return 8.0 + service.cpu_units * 4.0 * max(task.alpha, 1.0)

    def _wireless_delay_ms(self, runtime_user, scene) -> float:
        closest_node = next(node for node in scene.edge_nodes if node.node_id == runtime_user.closest_node_id)
        distance = runtime_user.distance_to(closest_node)
        return 0.5 + min(distance / 500.0, 8.0)
